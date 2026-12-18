"""
Local SWE-bench ImplementerAgent runner.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from base.engine.logs import logger
from base.runtime.env import Environment
from base.runtime.runner import Runner, StepRecord, LevelResult
from src.verifier import verify_notes, verify_notes_llm, parse_invalid_evidence_count
from src.repo_state import (
    is_disallowed_patch_path,
    is_source_like_path,
    normalize_repo_path,
    repository_state_fingerprint_pipeline,
)
from src.gate.active_observer import verification_kind, verification_scope

NO_PROGRESS_LIMIT = 8
MAX_UNCHARGED_PROTOCOL_RETRIES = 3
_REPO_STATE_MARKER = "__GATETREE_REPO_STATE__"
_REPO_FILES_MARKER = "__GATETREE_REPO_FILES__"
_REPO_STAT_MARKER = "__GATETREE_REPO_STAT__"
_REPO_CHECK_MARKER = "__GATETREE_REPO_CHECK__"
_REPO_CHECK_CODE_MARKER = "__GATETREE_REPO_CHECK_CODE__"
_READ_ONLY_COMMANDS = {
    "find_file",
    "finish",
    "goto",
    "open",
    "scroll_down",
    "scroll_up",
    "search_dir",
    "search_file",
    "state",
}

# Backward-compatible private alias used by existing path-policy regression tests.
_source_like_path = is_source_like_path


def _implementation_checkpoint_steps(max_steps: int) -> tuple[int, ...]:
    """Return sparse checkpoints for implementation tasks that have not edited source."""
    budget = max(0, int(max_steps))
    if budget < 12:
        return ()
    first = max(8, budget // 3)
    second = max(first + 4, (2 * budget) // 3)
    return tuple(step for step in (first, second) if step < budget)

def _action_signature(action: Any) -> str:
    """
    Stable signature of an action for loop detection. Keyed on the executed
    command (or action type + scalar params), deliberately EXCLUDING
    'reasoning' and 'notes' so near-identical prose doesn't mask a command that
    is in fact byte-identical.
    """
    if not isinstance(action, dict):
        return str(action)[:200]
    a = action.get("action", "")
    p = action.get("params", {}) or {}
    if isinstance(p, dict) and "commands" in p:
        commands = [str(command).strip() for command in p.get("commands") or []]
        return f"{a}:{commands}"
    if isinstance(p, dict) and "command" in p:
        return f"{a}:{(p.get('command') or '').strip()}"
    if isinstance(p, dict) and a == "error":
        return f"error:{(p.get('message') or '').strip()[:120]}"
    if isinstance(p, dict):
        scalars = {k: v for k, v in p.items()
                   if k not in ("reasoning", "notes") and isinstance(v, (str, int, float, bool))}
        return f"{a}:{sorted(scalars.items())}"
    return f"{a}:{str(p)[:160]}"


def _execution_actions(action: Any, remaining_steps: int) -> List[dict]:
    """Expand one model turn into its sequential environment actions.

    The logical step budget is charged once for the whole model turn.  A batch
    is therefore admitted in full whenever at least one logical step remains;
    its child commands are execution details, not additional budget steps.
    """
    if not isinstance(action, dict):
        return []
    if int(remaining_steps) <= 0:
        return []
    if action.get("action") != "aci_command_batch":
        return [action]
    commands = [
        str(command).strip()
        for command in (action.get("params", {}) or {}).get("commands", [])
        if str(command).strip()
    ]
    return [
        {
            "action": "aci_command",
            "params": {"command": command},
            "reasoning": action.get("reasoning", ""),
            # Publish response-level semantic notes once, not once per command.
            "notes": action.get("notes", []) if index == 0 else [],
        }
        for index, command in enumerate(commands)
    ]


def _requested_batch_commands(action: Any) -> List[str]:
    """Return the normalized commands requested by one batch response."""
    if not isinstance(action, dict) or action.get("action") != "aci_command_batch":
        return []
    return [
        str(command).strip()
        for command in (action.get("params", {}) or {}).get("commands", [])
        if str(command).strip()
    ]


def _command_from_action(action: Any) -> str:
    if not isinstance(action, dict):
        return ""
    return str((action.get("params", {}) or {}).get("command", "")).strip()


def _is_test_command(command: str) -> bool:
    """Backward-compatible test-only view of the general check classifier."""
    return verification_kind(command) == "test"


def _patch_summary_field(summary: str, field: str) -> str:
    # A command inside evidence= may legitimately contain a shell/regex pipe.
    # Only treat a pipe as a field boundary when a known `name=` follows it.
    field_names = "files|idea|covered|remaining|risk|evidence"
    match = re.search(
        rf"(?:^|\|\s*){re.escape(field)}\s*=\s*(.*?)"
        rf"(?=\s*\|\s*(?:{field_names})\s*=|$)",
        str(summary or ""),
        flags=re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip().rstrip("|").strip() if match else ""


_NO_REMAINING_VALUES = {"none", "n/a", "nothing", "no", "nil", "complete"}


def _acceptance_requirement_ids(task_instruction: str) -> tuple[str, ...]:
    """Read only checklist definitions injected by Planner, not incidental R-numbers."""
    marker = "=== ACCEPTANCE CHECKLIST ==="
    text = str(task_instruction or "")
    if marker not in text:
        return ()
    checklist = text.split(marker, 1)[1]
    found = re.findall(r"(?im)^\s*(R[1-9][0-9]*)\s*:", checklist)
    return tuple(dict.fromkeys(item.upper() for item in found))


def _referenced_requirement_ids(value: str) -> tuple[str, ...]:
    found = re.findall(r"(?i)\bR[1-9][0-9]*\b", str(value or ""))
    return tuple(dict.fromkeys(item.upper() for item in found))


def _completion_coverage(
    *,
    task_instruction: str,
    patch_summary: str,
    passed_checks: List[dict],
    failed_checks: List[dict],
) -> dict:
    """Evaluate requirement-to-command coverage without benchmark-specific rules."""
    required = _acceptance_requirement_ids(task_instruction)
    covered_text = _patch_summary_field(patch_summary, "covered")
    evidence_text = _patch_summary_field(patch_summary, "evidence")
    remaining_text = _patch_summary_field(patch_summary, "remaining")
    covered = _referenced_requirement_ids(covered_text)
    evidenced = _referenced_requirement_ids(evidence_text)
    remaining_ids = _referenced_requirement_ids(remaining_text)
    remaining_normalized = " ".join(remaining_text.lower().split())
    explicitly_complete = bool(
        remaining_text and remaining_normalized in _NO_REMAINING_VALUES
    )
    passing_commands = [
        str(check.get("command") or "").strip()
        for check in passed_checks
        if str(check.get("command") or "").strip()
    ]

    coverage_mapping_source = "patch_summary"
    if (
        required
        and all(requirement in covered for requirement in required)
        and explicitly_complete
        and passing_commands
        and not failed_checks
        and not remaining_ids
        and not all(requirement in evidenced for requirement in required)
    ):
        # The Worker explicitly claimed every checklist item complete and
        # supplied real passing commands. A missing R-id in the free-form
        # evidence field is a formatting gap, not missing behavioral evidence.
        # Never bridge a missing covered= claim.
        evidenced = covered
        coverage_mapping_source = "passed_checks_bridge"

    missing = tuple(
        requirement
        for requirement in required
        if requirement not in covered or requirement not in evidenced
    )
    if not required:
        # Compatibility for custom Planner surfaces: still require explicit
        # coverage/evidence claims instead of accepting an arbitrary green command.
        mapping_complete = bool(covered_text and evidence_text)
    else:
        mapping_complete = not missing

    complete = bool(
        mapping_complete
        and explicitly_complete
        and passing_commands
        and not failed_checks
        and not remaining_ids
    )
    return {
        "requirement_ids": list(required),
        "covered_requirement_ids": list(covered),
        "evidenced_requirement_ids": list(evidenced),
        "missing_requirement_ids": list(missing),
        "requirements_remaining_text": remaining_text,
        "coverage_complete": complete,
        "coverage_commands": passing_commands[-8:],
        "coverage_mapping_source": coverage_mapping_source,
    }


def _unresolved_failed_checks(checks: List[dict]) -> List[dict]:
    """Keep failures not covered by a later pass of the same or broader target."""
    unresolved: List[dict] = []
    for index, failure in enumerate(checks):
        if failure.get("status") != "fail":
            continue
        failure_scope = tuple(failure.get("verification_scope") or ())
        failure_target = failure_scope[0].rstrip("/") if failure_scope else ""
        failure_command = str(failure.get("command") or "").strip()
        resolved = False
        for passed in checks[index + 1 :]:
            if passed.get("status") != "pass" or passed.get("kind") != failure.get("kind"):
                continue
            passed_scope = tuple(passed.get("verification_scope") or ())
            passed_target = passed_scope[0].rstrip("/") if passed_scope else ""
            if failure_target and passed_target:
                resolved = bool(
                    failure_target == passed_target
                    or failure_target.startswith(passed_target + "/")
                )
            else:
                resolved = failure_command == str(passed.get("command") or "").strip()
            if resolved:
                break
        if not resolved:
            unresolved.append(failure)
    return unresolved


def _aggregate_execution_results(results: List[tuple]) -> tuple:
    """Combine sequential environment results into one observation for the next LLM turn."""
    if len(results) == 1:
        return results[0][1:]
    observations = []
    total_reward = 0.0
    done = False
    last_observation: Any = {}
    last_info: Dict[str, Any] = {}
    for index, (action, observation, reward, action_done, info) in enumerate(results, 1):
        command = str((action.get("params", {}) or {}).get("command", ""))
        output = (
            observation.get("output", observation)
            if isinstance(observation, dict)
            else observation
        )
        observations.append(
            f"[COMMAND {index}/{len(results)}] {command}\n{output}"
        )
        total_reward += float(reward or 0.0)
        done = bool(action_done)
        last_observation = observation
        last_info = info if isinstance(info, dict) else {"info": info}
    combined = dict(last_observation) if isinstance(last_observation, dict) else {}
    combined["message"] = f"Executed {len(results)} commands from one Worker response."
    combined["output"] = "\n\n".join(observations)
    combined["batch_size"] = len(results)
    combined_info = dict(last_info)
    combined_info.update({
        "batch_size": len(results),
        "batch_results": [
            {
                "action": action,
                "observation": observation,
                "reward": reward,
                "done": action_done,
                "info": info,
            }
            for action, observation, reward, action_done, info in results
        ],
    })
    return combined, total_reward, done, combined_info


def _usage_snapshot(agent: Any) -> Dict[str, Any]:
    """Return cumulative Worker + distinct summarizer usage."""
    llms = []
    primary = getattr(agent, "llm", None)
    if primary is not None:
        llms.append(primary)
    memory = getattr(agent, "memory", None)
    summarizer = getattr(memory, "summarizer_llm", None) if memory is not None else None
    if summarizer is not None and summarizer is not primary:
        llms.append(summarizer)
    totals = {
        "model": "",
        "total_cost": 0.0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "length_exhaustion_count": 0,
    }
    for llm in llms:
        try:
            summary = llm.get_usage_summary()
        except Exception:
            continue
        if not totals["model"]:
            totals["model"] = str(summary.get("model", "") or "")
        totals["total_cost"] += float(summary.get("total_cost", 0.0) or 0.0)
        totals["total_input_tokens"] += int(summary.get("total_input_tokens", 0) or 0)
        totals["total_output_tokens"] += int(summary.get("total_output_tokens", 0) or 0)
        totals["length_exhaustion_count"] += int(
            summary.get("length_exhaustion_count", 0) or 0
        )
    return totals


def _usage_delta(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Convert cumulative usage into one delegation's non-negative increment."""
    return {
        "model": after.get("model") or before.get("model") or "",
        "total_cost": max(
            0.0,
            float(after.get("total_cost", 0.0) or 0.0)
            - float(before.get("total_cost", 0.0) or 0.0),
        ),
        "total_input_tokens": max(
            0,
            int(after.get("total_input_tokens", 0) or 0)
            - int(before.get("total_input_tokens", 0) or 0),
        ),
        "total_output_tokens": max(
            0,
            int(after.get("total_output_tokens", 0) or 0)
            - int(before.get("total_output_tokens", 0) or 0),
        ),
        "length_exhaustion_count": max(
            0,
            int(after.get("length_exhaustion_count", 0) or 0)
            - int(before.get("length_exhaustion_count", 0) or 0),
        ),
    }

@dataclass(frozen=True)
class RepoState:
    """Repository identity and patch evidence captured by one executor call."""

    revision: Optional[str] = None
    source_files: Tuple[str, ...] = ()
    all_changed_files: Tuple[str, ...] = ()
    invalid_files: Tuple[str, ...] = ()
    diff_stat: str = ""
    diff_check: str = ""
    diff_check_code: Optional[int] = None
    inspection_error: str = ""


async def _current_repo_state(env: Environment) -> RepoState:
    """Capture revision and tracked/untracked deliverable paths in one command."""
    executor = getattr(env, "_executor", None)
    if executor is None or not hasattr(executor, "execute_command"):
        return RepoState()
    repo_path = str(getattr(executor, "repo_path", "") or "").strip()
    if not repo_path.startswith("/"):
        return RepoState()
    import shlex
    command = (
        f"cd {shlex.quote(repo_path)} && "
        f"revision=$({repository_state_fingerprint_pipeline()}) && "
        f"printf '%s\\n%s\\n%s\\n' {_REPO_STATE_MARKER!r} \"$revision\" {_REPO_FILES_MARKER!r} && "
        "{ git -c core.fileMode=false diff --name-only HEAD -- .; "
        "git ls-files --others --exclude-standard; } && "
        f"printf '%s\\n' {_REPO_STAT_MARKER!r} && "
        "git -c core.fileMode=false diff --no-ext-diff --stat HEAD -- .; "
        f"printf '%s\\n' {_REPO_CHECK_MARKER!r}; "
        "git -c core.fileMode=false diff --check HEAD -- .; check_code=$?; "
        f"printf '%s\\n%s\\n' {_REPO_CHECK_CODE_MARKER!r} \"$check_code\""
    )
    try:
        output, code = await executor.execute_command(command, timeout=20)
    except TypeError:
        output, code = await executor.execute_command(command)
    except Exception:
        return RepoState()
    if code not in (0, None):
        return RepoState()
    lines = str(output or "").splitlines()
    try:
        marker_index = lines.index(_REPO_STATE_MARKER)
        revision = lines[marker_index + 1].strip() or None
    except (ValueError, IndexError):
        return RepoState()
    payload = lines[marker_index + 2 :]
    if payload and payload[0] == _REPO_FILES_MARKER:
        payload = payload[1:]
        try:
            stat_index = payload.index(_REPO_STAT_MARKER)
            check_index = payload.index(_REPO_CHECK_MARKER)
            code_index = payload.index(_REPO_CHECK_CODE_MARKER)
            file_lines = payload[:stat_index]
            stat_lines = payload[stat_index + 1 : check_index]
            check_lines = payload[check_index + 1 : code_index]
            check_code = int(payload[code_index + 1])
        except (ValueError, IndexError):
            return RepoState(inspection_error="malformed repository-state payload")
    else:
        # Backward-compatible parsing for simple/fake executors.
        file_lines = payload
        stat_lines = []
        check_lines = []
        check_code = 0
    all_files = tuple(dict.fromkeys(
        normalized
        for normalized in (normalize_repo_path(line) for line in file_lines)
        if normalized
    ))
    source_files = tuple(path for path in all_files if is_source_like_path(path))
    invalid_files = tuple(path for path in all_files if is_disallowed_patch_path(path))
    return RepoState(
        revision=revision,
        source_files=source_files,
        all_changed_files=all_files,
        invalid_files=invalid_files,
        diff_stat="\n".join(stat_lines).strip(),
        diff_check="\n".join(check_lines).strip(),
        diff_check_code=check_code,
    )


def _patch_evidence_from_repo_state(state: RepoState) -> Dict[str, Any]:
    """Convert the cached combined sample into the final structured evidence."""
    if state.inspection_error:
        return {
            "patch_state": "unknown",
            "changed_files": [],
            "all_changed_files": [],
            "invalid_files": [],
            "diff_stat": "",
            "diff_check": "",
            "patch_valid": False,
            "validation_issues": [state.inspection_error],
            "inspection_error": state.inspection_error,
        }
    validation_issues = []
    if state.invalid_files:
        validation_issues.append(
            "generated/transient files present: " + ", ".join(state.invalid_files[:8])
        )
    if state.diff_check_code not in (0, None):
        detail = " ".join(state.diff_check.split())[:800]
        validation_issues.append(
            "git diff --check failed" + (f": {detail}" if detail else "")
        )
    return {
        "patch_state": "nonempty" if state.source_files else "none",
        "changed_files": list(state.source_files),
        "all_changed_files": list(state.all_changed_files),
        "invalid_files": list(state.invalid_files),
        "diff_stat": state.diff_stat,
        "diff_check": state.diff_check,
        "patch_valid": not validation_issues,
        "validation_issues": validation_issues,
        "inspection_error": "",
        "repo_revision": state.revision,
        "artifact_fingerprint": state.revision,
    }


async def _current_source_diff_files(env: Environment) -> List[str]:
    """Compatibility wrapper around the combined repository-state sampler."""
    return list((await _current_repo_state(env)).source_files)


async def _current_repo_revision(env: Environment) -> Optional[str]:
    """Compatibility wrapper around the combined repository-state sampler."""
    return (await _current_repo_state(env)).revision


def _action_may_modify_source(action: Any) -> bool:
    """Conservatively identify actions after which repo state must be refreshed."""
    if not isinstance(action, dict):
        return True
    action_name = str(action.get("action", "") or "").lower()
    if action_name in {"error", "finish"}:
        return False
    if action_name == "edit_file":
        return True
    params = action.get("params", {}) or {}
    command = str(params.get("command", "") or "") if isinstance(params, dict) else ""
    command_head = command.split(maxsplit=1)[0].lower() if command else ""
    return command_head not in _READ_ONLY_COMMANDS


class RepoStateTracker:
    """Cache repository state and refresh once after one or more possible mutations."""

    def __init__(self, env: Environment) -> None:
        self.env = env
        self.state = RepoState()
        self.initialized = False

    async def initialize(self) -> RepoState:
        if not self.initialized:
            self.state = await _current_repo_state(self.env)
            self.initialized = True
        return self.state

    async def after_actions(self, actions: List[Any]) -> RepoState:
        if not self.initialized or any(_action_may_modify_source(action) for action in actions):
            self.state = await _current_repo_state(self.env)
            self.initialized = True
        return self.state

    async def after_action(self, action: Any) -> RepoState:
        return await self.after_actions([action])


async def _publish_notes(
    shared: Any,
    note_entries: List[dict],
    *,
    thread_id: int,
    delegation_id: int,
    task_instruction: str,
    branch_id: str,
    repo_revision: Optional[str],
    evidence: dict,
) -> tuple[int, int, int, int, List[str]]:
    """Push a note batch through SharedLessons/ContextGate with consistent accounting."""
    if shared is None:
        return 0, 0, 0, 0, []
    emitted = 0
    suppressed_tried = 0
    suppressed_claim = 0
    suppressed_patch_summary = 0
    rejected: List[str] = []

    for note_entry in note_entries:
        type_name = note_entry.get("type", "")
        try:
            note_kwargs = {
                "thread_id": thread_id,
                "type": type_name,
                "content": note_entry.get("content", ""),
                "delegation_id": delegation_id,
                "task_instruction": task_instruction,
            }
            if hasattr(shared, "propose"):
                result = await shared.propose(
                    **note_kwargs,
                    evidence=evidence,
                    branch_id=branch_id,
                    repo_revision=repo_revision,
                    # A PATCH_SUMMARY is a rolling checkpoint for one Worker
                    # delegation. Later concrete verification refines that
                    # checkpoint; it is not a competing fact at version 1.
                    advance_version=(type_name == "PATCH_SUMMARY"),
                )
            else:
                result = await shared.note(**note_kwargs)
            if result is None:
                if type_name == "CLAIM":
                    suppressed_claim += 1
                elif type_name == "PATCH_SUMMARY":
                    suppressed_patch_summary += 1
                else:
                    suppressed_tried += 1
            else:
                emitted += 1
        except Exception as note_err:
            rejected.append(f"[{type_name}] {note_err}")
    return emitted, suppressed_tried, suppressed_claim, suppressed_patch_summary, rejected

def _patch_ready_block_reason_from_notes(notes: List[Any]) -> str:
    """Detect explicit local failure notes after a patch-ready checkpoint."""
    for note in notes or []:
        if not isinstance(note, dict):
            continue
        type_name = str(note.get("type", "")).upper()
        if type_name == "FAIL":
            content = " ".join(str(note.get("content", "")).split())
            if content:
                return f"local FAIL after patch-ready checkpoint: {content[:160]}"
            return "local FAIL after patch-ready checkpoint"
    return ""

class SWEBenchImplementerRunner(Runner):
    """Runner for ImplementerAgent (standard agent-environment loop) for SWE-bench."""

    step_timeout: Optional[float] = None
    step_timeout_retries: int = 1
    exec_timeout: Optional[float] = None
    patch_ready_checkpoint_enabled: bool = True
    patch_ready_auto_finish_after_steps: Optional[int] = 1
    patch_summary_finish_handoff_enabled: bool = False
    agent_stop_perf: Optional[float] = None
    note_verifier_mode: str = "deterministic"

    @staticmethod
    def _record_branch_step(env: Environment) -> None:
        """Persist step progress even if the enclosing delegation is cancelled."""
        current = int(getattr(env, "_solver_branch_steps_used", 0) or 0)
        setattr(env, "_solver_branch_steps_used", current + 1)

    def _remaining_agent_seconds(self) -> Optional[float]:
        """Return the live agent-work budget, excluding the grading reserve."""
        if self.agent_stop_perf is None:
            return None
        return max(0.0, self.agent_stop_perf - time.perf_counter())

    def _effective_timeout(self, configured: Optional[float]) -> Optional[float]:
        """Clamp a call timeout to the task's remaining agent-work budget."""
        configured_timeout = (
            None
            if configured is None or float(configured) <= 0
            else float(configured)
        )
        remaining = self._remaining_agent_seconds()
        if remaining is None:
            return configured_timeout
        if remaining <= 0:
            return 0.0
        # Leave a small scheduling margin so the solver can hand control back
        # to the Planner before the grading reserve begins.
        available = max(0.0, remaining - 1.0)
        if configured_timeout is None:
            return available
        return min(configured_timeout, available)

    async def run(self, agent, env: Environment, *, resume_agent: bool = False) -> LevelResult:
        """Run ImplementerAgent with standard interaction loop."""
        import inspect
        from base.engine.logs import LogLevel

        logger.info(f"[SWEBenchImplementerRunner] Starting ImplementerAgent execution")
        usage_before = _usage_snapshot(agent)

        try:
            info = env.get_basic_info()
            if resume_agent and hasattr(agent, "resume"):
                agent.resume(info)
            elif not resume_agent:
                agent.reset(info)

            env._done = False
            env._steps = 0
            if not resume_agent:
                env._command_history = []
            state_info = env._aci_manager.state.to_status_line()
            obs = {
                "message": (
                    "Planner updated the delegation. Worker memory and repository state are preserved."
                    if resume_agent
                    else "Starting Worker. Repository state is ready."
                ),
                "output": (
                    f"Environment ready (preserved state).\n{state_info}\n\n"
                    + (
                        "Continue from your retained memory using the Planner's latest task and context."
                        if resume_agent
                        else "Begin the delegated task."
                    )
                ),
                "state_info": state_info,
                "current_step": 0,
                "max_steps": getattr(getattr(env, "config", None), "max_steps", info.max_steps),
                "repo": getattr(getattr(env, "instance", None), "repo", None),
            }
            resume_notice = str(getattr(agent, "pending_resume_notice", "") or "").strip()
            if resume_notice:
                obs["output"] = f"{obs['output']}\n\n{resume_notice}"
                obs["batch_resume_notice"] = resume_notice
                setattr(agent, "pending_resume_notice", "")

            history = []
            interaction_steps = 0
            model_turns = 0
            protocol_error_count = 0
            timeout_error_count = 0
            protocol_retries_exhausted = False
            total_reward = 0.0
            max_steps = info.max_steps
            logger.info(
                "[SWEBenchImplementerRunner] runtime budget: "
                f"max_steps={max_steps}, config_max_steps="
                f"{getattr(getattr(env, 'config', None), 'max_steps', None)}, "
                f"agent_stop_perf={self.agent_stop_perf}"
            )
            last_execution_sig = ""
            repeated_execution_commands = 0
            patch_ready_enabled = bool(getattr(self, "patch_ready_checkpoint_enabled", False))
            patch_ready_auto_finish_after = getattr(
                self,
                "patch_ready_auto_finish_after_steps",
                1,
            )
            patch_ready_step: Optional[int] = None
            patch_ready_summary = ""
            patch_ready_files: List[str] = []
            source_diff_nudge_step: Optional[int] = None
            implementation_checkpoints = set(_implementation_checkpoint_steps(max_steps))
            latest_valid_patch_summary = ""
            execution_log: List[dict] = []
            patch_summary_finish_handoff_enabled = bool(
                getattr(self, "patch_summary_finish_handoff_enabled", False)
            )
            shared = getattr(agent, "shared_lessons", None)
            repo_state_enabled = bool(
                patch_ready_enabled
                or (shared is not None and hasattr(shared, "propose"))
                or (shared is not None and hasattr(shared, "observe_execution"))
            )
            repo_state_tracker = RepoStateTracker(env) if repo_state_enabled else None
            repo_state = (
                await repo_state_tracker.initialize()
                if repo_state_tracker is not None
                else RepoState()
            )

            for _ in range(max_steps + MAX_UNCHARGED_PROTOCOL_RETRIES):
                if interaction_steps >= max_steps:
                    break
                current_step = interaction_steps + 1
                if self.agent_stop_perf is not None and time.perf_counter() >= self.agent_stop_perf:
                    logger.info(
                        f"[SWEBenchImplementerRunner] wall-clock reserve reached at step "
                        f"{current_step}; stopping ImplementerAgent so the task can grade in time "
                        f"(repo edits preserved for the PlannerAgent's submit)."
                    )
                    break
                logger.log_payload(LogLevel.INFO, "Environment Observation", obs)

                step_result = None
                model_timeout_exhausted = False
                for timeout_attempt in range(self.step_timeout_retries + 1):
                    effective_step_timeout = self._effective_timeout(self.step_timeout)
                    if effective_step_timeout is not None and effective_step_timeout <= 0:
                        model_timeout_exhausted = True
                        break
                    try:
                        if effective_step_timeout:
                            step_result = await asyncio.wait_for(
                                agent.step(
                                    observation=obs,
                                    history=history,
                                    current_step=current_step,
                                    max_steps=max_steps,
                                ),
                                timeout=effective_step_timeout,
                            )
                        else:
                            step_result = await agent.step(
                                observation=obs,
                                history=history,
                                current_step=current_step,
                                max_steps=max_steps,
                            )
                        break
                    except asyncio.TimeoutError:
                        model_turns += 1
                        timeout_error_count += 1
                        remaining = self._remaining_agent_seconds()
                        can_retry = (
                            timeout_attempt < self.step_timeout_retries
                            and (remaining is None or remaining > 2.0)
                        )
                        timeout_info = {
                            "error": "step_timeout",
                            "timeout_s": effective_step_timeout,
                            "attempt": timeout_attempt + 1,
                            "max_attempts": self.step_timeout_retries + 1,
                            "retrying": can_retry,
                            "remaining_agent_seconds": remaining,
                        }
                        history.append(StepRecord(
                            observation=obs,
                            action={"error": "step_timeout"},
                            reward=0.0,
                            raw_response="step timeout",
                            done=not can_retry,
                            info=timeout_info,
                            raw_input=None,
                        ))
                        if can_retry:
                            timeout_label = (
                                f"{effective_step_timeout:.1f}s"
                                if effective_step_timeout is not None
                                else "the model transport limit"
                            )
                            logger.warning(
                                "[SWEBenchImplementerAgent] model step timed out after "
                                f"{timeout_label}; preserving context and retrying "
                                f"logical step {current_step} ({timeout_attempt + 1}/"
                                f"{self.step_timeout_retries + 1})."
                            )
                            continue
                        model_timeout_exhausted = True
                        logger.error(
                            "[SWEBenchImplementerAgent] model step timeout retries exhausted "
                            f"at logical step {current_step}; returning control to Planner."
                        )
                        break

                if model_timeout_exhausted or step_result is None:
                    interaction_steps += 1
                    self._record_branch_step(env)
                    if not history or not history[-1].done:
                        history.append(StepRecord(
                            observation=obs,
                            action={"error": "step_timeout"},
                            reward=0.0,
                            raw_response="agent work deadline reached",
                            done=True,
                            info={
                                "error": "step_timeout",
                                "deadline_exhausted": True,
                                "remaining_agent_seconds": self._remaining_agent_seconds(),
                            },
                            raw_input=None,
                        ))
                    break

                if isinstance(step_result, (list, tuple)):
                    if len(step_result) == 3:
                        action, raw_response, raw_input = step_result
                    elif len(step_result) == 2:
                        action, raw_response = step_result
                        raw_input = None
                    else:
                        raise ValueError(f"agent.step returned {len(step_result)} values")
                else:
                    raise TypeError(f"agent.step returned unsupported type: {type(step_result)}")

                model_turns += 1
                is_protocol_error = action.get("action") == "error"
                if is_protocol_error:
                    protocol_error_count += 1
                expanded_actions = _execution_actions(
                    action,
                    max_steps - interaction_steps,
                )
                requested_batch_commands = _requested_batch_commands(action)

                # Preserve the old seven-command tolerance while measuring a
                # repeated batch by the real commands it would execute. Without
                # this weighting, a four-command batch could repeat seven times
                # and spend 28 commands before the eighth model turn stopped it.
                sig = _action_signature(action)
                no_progress_stop = False
                if expanded_actions and not is_protocol_error:
                    prior_repeat = (
                        repeated_execution_commands
                        if sig and sig == last_execution_sig
                        else 0
                    )
                    allowed_repeat = max(0, (NO_PROGRESS_LIMIT - 1) - prior_repeat)
                    if prior_repeat and len(expanded_actions) > allowed_repeat:
                        expanded_actions = expanded_actions[:allowed_repeat]
                        no_progress_stop = True

                    if expanded_actions:
                        if sig and sig == last_execution_sig:
                            repeated_execution_commands = prior_repeat + len(expanded_actions)
                        else:
                            last_execution_sig = sig
                            repeated_execution_commands = len(expanded_actions)

                logger.info(f"\n[SWEBench ImplementerAgent Step {current_step}/{max_steps}] ACTION: {action}")

                thread_id = getattr(agent, "thread_id", 0)
                delegation_id = getattr(agent, "delegation_id", 0)  #
                patch_summary_channel_enabled = bool(
                    shared is not None
                    and getattr(shared, "feature_flags", {}).get("patch_summary_enabled", False)
                )
                initial_notes = list(action.get("notes") or [])
                if getattr(self, "note_verifier_mode", "deterministic") == "llm":
                    notes_to_emit, verify_status = await verify_notes_llm(
                        initial_notes, getattr(agent, "llm", None)
                    )
                else:
                    notes_to_emit, verify_status = verify_notes(initial_notes)
                notes_verifier_dropped_patch_summary = parse_invalid_evidence_count(verify_status)
                valid_patch_summaries = [
                    n.get("content", "")
                    for n in notes_to_emit
                    if n.get("type") == "PATCH_SUMMARY"
                ]
                repo_revision = (
                    repo_state.revision
                    if shared is not None and hasattr(shared, "propose")
                    else None
                )
                evidence_text = str(
                    obs.get("output", obs) if isinstance(obs, dict) else obs
                )
                evidence_digest = hashlib.sha256(
                    evidence_text.encode("utf-8", errors="replace")
                ).hexdigest()
                evidence = {
                    "id": f"observation:{evidence_digest[:16]}",
                    "kind": "observation",
                    "digest": evidence_digest,
                    "excerpt": evidence_text[-1200:],
                }
                notes_emitted_ok, notes_suppressed_tried, notes_suppressed_claim, notes_suppressed_patch_summary, notes_rejected = (
                    await _publish_notes(
                        shared,
                        notes_to_emit,
                        thread_id=thread_id,
                        delegation_id=delegation_id,
                        task_instruction=getattr(agent, "current_instruction", ""),
                        branch_id=getattr(agent, "branch_id", str(thread_id)),
                        repo_revision=repo_revision,
                        evidence=evidence,
                    )
                )

                if patch_summary_channel_enabled and valid_patch_summaries:
                    latest_valid_patch_summary = valid_patch_summaries[-1]

                total_suppressed = (notes_suppressed_tried + notes_suppressed_claim
                                    + notes_suppressed_patch_summary
                                    + notes_verifier_dropped_patch_summary)
                if notes_emitted_ok or notes_rejected or total_suppressed or initial_notes:
                    logger.info(
                        f"[SWEBenchImplementerAgent] notes: {notes_emitted_ok} emitted, "
                        f"{notes_suppressed_tried} tried-suppressed, "
                        f"{notes_suppressed_claim} claim-suppressed, "
                        f"{notes_suppressed_patch_summary} patch-summary-suppressed, "
                        f"{notes_verifier_dropped_patch_summary} patch-summary-invalid-evidence-dropped, "
                        f"{len(notes_rejected)} rejected, verify={verify_status} "
                        f"(initial={len(initial_notes)})"
                    )

                if action.get("action") == "error":
                    err_msg = action.get("params", {}).get("message", "parse error")
                    notes_msg = (
                        f" (NOTE parse: {notes_emitted_ok} ok, {len(notes_rejected)} bad: {notes_rejected[:2]})"
                        if (notes_emitted_ok or notes_rejected) else ""
                    )
                    ack = (
                        f"PARSE_ERROR: {err_msg}{notes_msg}\n"
                        "Your next response MUST contain DISCUSSION and COMMAND in order; "
                        "NOTE is optional."
                    )
                    obs_next = {
                        "message": "parse_error",
                        "output": ack,
                        "state_info": getattr(env, "_aci_manager", None) and env._aci_manager.state.to_status_line() or "(no aci state)",
                        "current_step": current_step,
                        "max_steps": max_steps,
                    }
                    reward = 0.0
                    done = False
                    step_info = {"parse_error": True}
                else:
                    execution_results = []
                    timed_out_action = None
                    timed_out_seconds = None
                    if expanded_actions:
                        # One Worker response is one logical Implementer step,
                        # even when it contains several sequential commands.
                        interaction_steps += 1
                        self._record_branch_step(env)
                    for execution_action in expanded_actions:
                        # SWEBenchEnvironment also keeps an internal step
                        # counter. Keep every child command in this batch on
                        # the same logical step so its environment-side cap and
                        # logs agree with the runner's turn-level accounting.
                        if hasattr(env, "_steps"):
                            env._steps = max(0, interaction_steps - 1)
                        try:
                            effective_exec_timeout = self._effective_timeout(self.exec_timeout)
                            if effective_exec_timeout is not None and effective_exec_timeout <= 0:
                                raise asyncio.TimeoutError
                            if effective_exec_timeout:
                                execution_result = await asyncio.wait_for(
                                    env.step(execution_action), timeout=effective_exec_timeout
                                )
                            else:
                                execution_result = await env.step(execution_action)
                        except asyncio.TimeoutError:
                            timed_out_action = execution_action
                            timed_out_seconds = effective_exec_timeout
                            remaining = self._remaining_agent_seconds()
                            command = _command_from_action(execution_action)
                            timeout_label = (
                                f"{effective_exec_timeout:.1f}s"
                                if effective_exec_timeout is not None
                                else "the environment execution limit"
                            )
                            timeout_observation = {
                                "message": "command_timeout",
                                "output": (
                                    f"COMMAND_TIMEOUT: `{command}` exceeded the "
                                    f"{timeout_label}. "
                                    "The remaining commands in this response were not executed. "
                                    "Inspect the current repository state and continue with a "
                                    "smaller command, a targeted edit, or a partial handoff."
                                ),
                                "command": command,
                                "exit_code": 124,
                                "timed_out": True,
                                "timeout_s": effective_exec_timeout,
                                "remaining_agent_seconds": remaining,
                                "state_info": (
                                    getattr(env, "_aci_manager", None)
                                    and env._aci_manager.state.to_status_line()
                                    or "(no aci state)"
                                ),
                            }
                            timeout_info = {
                                "error": "exec_timeout",
                                "command": command,
                                "timeout_s": effective_exec_timeout,
                                "remaining_agent_seconds": remaining,
                                "continuing": bool(remaining is None or remaining > 1.0),
                            }
                            execution_results.append(
                                (execution_action, timeout_observation, 0.0, False, timeout_info)
                            )
                            break
                        execution_results.append((execution_action, *execution_result))
                        if execution_result[2]:
                            break

                    if timed_out_action is not None:
                        timeout_error_count += 1
                        logger.warning(
                            f"[SWEBenchImplementerAgent] env.step timed out after "
                            f"{timed_out_seconds}s at step {interaction_steps}; returning a "
                            "structured timeout observation so the Worker can continue."
                        )

                    if not execution_results:
                        obs_next = {
                            "message": "empty_batch",
                            "output": "No executable commands remained in this response.",
                            "state_info": state_info,
                        }
                        reward = 0.0
                        done = False
                        step_info = {"empty_batch": True}
                    else:
                        for (
                            executed_action,
                            executed_observation,
                            _executed_reward,
                            _executed_done,
                            _executed_info,
                        ) in execution_results:
                            command = _command_from_action(executed_action)
                            observation_dict = (
                                executed_observation
                                if isinstance(executed_observation, dict)
                                else {}
                            )
                            exit_code = observation_dict.get("exit_code")
                            output = str(
                                observation_dict.get("output", executed_observation) or ""
                            )
                            validation_kind = verification_kind(command)
                            execution_log.append({
                                "command": command,
                                "exit_code": exit_code,
                                "status": (
                                    "pass" if exit_code == 0
                                    else "fail" if exit_code is not None
                                    else "unknown"
                                ),
                                "kind": validation_kind,
                                "verification_scope": list(
                                    verification_scope(command)
                                ),
                                "is_verification": bool(validation_kind),
                                "is_test": validation_kind == "test",
                                "output_tail": output[-800:],
                            })
                        obs_next, reward, done, step_info = _aggregate_execution_results(
                            execution_results
                        )

                    if requested_batch_commands:
                        executed_commands = [
                            _command_from_action(execution_action)
                            for execution_action, *_ in execution_results
                        ]
                        omitted_commands = requested_batch_commands[len(executed_commands):]
                        if no_progress_stop:
                            omission_reason = "no_progress_guard"
                        elif done and omitted_commands:
                            omission_reason = "environment_done"
                        elif timed_out_action is not None and omitted_commands:
                            omission_reason = "command_timeout"
                        elif omitted_commands:
                            omission_reason = "step_budget"
                        else:
                            omission_reason = ""
                        batch_metadata = {
                            "requested_commands": requested_batch_commands,
                            "executed_commands": executed_commands,
                            "omitted_commands": omitted_commands,
                            "requested_count": len(requested_batch_commands),
                            "executed_count": len(executed_commands),
                            "omitted_count": len(omitted_commands),
                            "omission_reason": omission_reason,
                        }
                        if isinstance(step_info, dict):
                            step_info = dict(step_info)
                            step_info.update(batch_metadata)
                        if isinstance(obs_next, dict):
                            obs_next = dict(obs_next)
                            obs_next.update(batch_metadata)
                            if omitted_commands:
                                notice = (
                                    "BATCH_PARTIAL: requested "
                                    f"{len(requested_batch_commands)}, executed "
                                    f"{len(executed_commands)}, omitted "
                                    f"{len(omitted_commands)} ({omission_reason}). "
                                    "Omitted commands were not executed: "
                                    + repr(omitted_commands)
                                )
                                obs_next["message"] = notice
                                obs_next["output"] = (
                                    str(obs_next.get("output", "")).rstrip()
                                    + "\n\n"
                                    + notice
                                ).strip()
                                # A read-only probe can exhaust its local cap and
                                # then resume the same Worker under a new Planner
                                # delegation. Carry the terminal correction across
                                # that boundary so memory cannot imply the full
                                # requested batch ran.
                                setattr(agent, "pending_resume_notice", notice)

                    if no_progress_stop:
                        logger.info(
                            "[SWEBenchImplementerAgent] no-progress early stop: "
                            "repeated action reached the seven-command tolerance; "
                            f"ending ImplementerAgent (sig={sig[:100]!r})"
                        )
                        done = True
                        if isinstance(step_info, dict):
                            step_info = dict(step_info)
                            step_info.update({
                                "no_progress_stop": True,
                                "repeated_action": sig[:160],
                            })

                if repo_state_tracker is not None and not is_protocol_error:
                    state_actions = [item[0] for item in execution_results]
                    repo_state = await repo_state_tracker.after_actions(state_actions)

                gate_observer = getattr(shared, "observe_execution", None)
                if gate_observer is not None:
                    gate_results = (
                        execution_results
                        if not is_protocol_error and "execution_results" in locals()
                        else [(action, obs_next, reward, done, step_info)]
                    )
                    for gate_action, gate_obs, _gate_reward, _gate_done, gate_info in gate_results:
                        try:
                            command = str(gate_action.get("params", {}).get("command", ""))
                            command_head = command.split(maxsplit=1)[0].lower() if command else ""
                            source_files = (
                                list(repo_state.source_files)
                                if gate_action.get("action") in {"edit_file", "finish"}
                                or command_head in {"create", "delete_lines", "edit", "insert", "str_replace"}
                                else []
                            )
                            post_revision = repo_state.revision
                            observed = await gate_observer(
                                action=gate_action,
                                observation=gate_obs,
                                step_info=gate_info,
                                thread_id=thread_id,
                                branch_id=getattr(agent, "branch_id", str(thread_id)),
                                delegation_id=delegation_id,
                                task_instruction=getattr(agent, "current_instruction", ""),
                                repo_revision=post_revision,
                                source_files=source_files,
                            )
                            if observed:
                                logger.info(
                                    "[GateAgent] actively published execution result(s): "
                                    + ", ".join(record.record_id for record in observed)
                                )
                        except Exception as gate_err:
                            logger.warning(
                                f"[GateAgent] execution observation failed without blocking branch: {gate_err}"
                            )
                if (
                    done
                    and patch_summary_finish_handoff_enabled
                    and patch_summary_channel_enabled
                    and (valid_patch_summaries or latest_valid_patch_summary)
                    and isinstance(step_info, dict)
                    and isinstance(step_info.get("finish_result"), dict)
                ):
                    latest_patch_summary = (
                        valid_patch_summaries[-1]
                        if valid_patch_summaries
                        else latest_valid_patch_summary
                    )
                    finish_result = dict(step_info["finish_result"])
                    if str(finish_result.get("status", "")).lower() == "done":
                        marker = getattr(shared, "mark_patch_summary_final", None)
                        if marker is not None:
                            try:
                                await marker(thread_id, delegation_id, latest_patch_summary)
                            except Exception as mark_err:
                                logger.warning(
                                    "[SWEBenchImplementerRunner] failed to finalize "
                                    f"PATCH_SUMMARY: {mark_err}"
                                )
                    finish_result.setdefault("patch_summary", latest_patch_summary)
                    finish_message = str(finish_result.get("message", "") or "").strip()
                    if latest_patch_summary not in finish_message:
                        finish_result["message"] = (
                            f"{finish_message}\n\nPATCH_SUMMARY: {latest_patch_summary}"
                            if finish_message else f"PATCH_SUMMARY: {latest_patch_summary}"
                        )
                    step_info = dict(step_info)
                    step_info["finish_result"] = finish_result
                    if isinstance(obs_next, dict):
                        obs_next = dict(obs_next)
                        obs_out = str(obs_next.get("output", "") or "")
                        if latest_patch_summary not in obs_out:
                            obs_next["output"] = (
                                f"{obs_out}\nPATCH_SUMMARY: {latest_patch_summary}"
                                if obs_out else f"PATCH_SUMMARY: {latest_patch_summary}"
                            )

                auto_finish_result = None
                patch_ready_note_block = (
                    _patch_ready_block_reason_from_notes(notes_to_emit)
                    if patch_ready_enabled else ""
                )
                if patch_ready_enabled and patch_ready_note_block and patch_ready_step is not None:
                    logger.info(
                        "[SWEBenchImplementerRunner] clearing patch-ready checkpoint: "
                        f"{patch_ready_note_block[:200]}"
                    )
                    patch_ready_step = None
                    patch_ready_summary = ""
                    patch_ready_files = []
                if patch_ready_enabled and valid_patch_summaries and not done and not patch_ready_note_block:
                    source_files = list(repo_state.source_files)
                    if source_files:
                        current_summary = valid_patch_summaries[-1]
                        if patch_ready_step is None:
                            patch_ready_step = current_step
                        patch_ready_summary = current_summary
                        patch_ready_files = source_files
                        nudge = (
                            "\n\nPATCH_READY_CHECKPOINT: You emitted a valid "
                            "PATCH_SUMMARY and the working tree has source diffs "
                            f"({', '.join(source_files[:5])}). "
                            "If the last command did not reveal a local FAIL, "
                            "your next command should be `finish done ...` with "
                            "that PATCH_SUMMARY. Do not keep exploring, do not "
                            "run broad suites, and do not chase unrelated local "
                            "failures. Only run one more focused command if the "
                            "last observation specifically left the candidate "
                            "unverified."
                        )
                        if isinstance(obs_next, dict):
                            obs_next = dict(obs_next)
                            obs_next["output"] = str(obs_next.get("output", "")) + nudge
                            obs_next["patch_ready_checkpoint"] = True

                if (
                    patch_ready_enabled
                    and not done
                    and not valid_patch_summaries
                    and not patch_ready_note_block
                ):
                    source_files = list(repo_state.source_files)
                    is_read_only = bool(
                        getattr(getattr(env, "_aci_manager", None), "read_only", False)
                    )
                    if (
                        current_step in implementation_checkpoints
                        and not is_read_only
                        and not source_files
                    ):
                        urgency = "strong" if current_step == max(implementation_checkpoints) else "early"
                        nudge = (
                            "\n\nIMPLEMENTATION_CHECKPOINT: This is an "
                            f"{urgency} checkpoint and there is still no source diff after "
                            f"{current_step} execution steps. Stop broad or repeated inspection. "
                            "Your next command must either make the smallest evidence-backed "
                            "source edit, run one targeted command that decides between concrete "
                            "edits, or `finish partial` with the exact blocker. Do not reopen "
                            "already inspected regions without new failed evidence."
                        )
                        if isinstance(obs_next, dict):
                            obs_next = dict(obs_next)
                            obs_next["output"] = str(obs_next.get("output", "")) + nudge
                            obs_next["implementation_checkpoint"] = urgency
                    if source_files and (
                        source_diff_nudge_step is None
                        or (current_step - source_diff_nudge_step) >= 3
                    ):
                        source_diff_nudge_step = current_step
                        nudge = (
                            "\n\nSOURCE_DIFF_CHECKPOINT: The working tree now has "
                            f"source diffs ({', '.join(source_files[:5])}) but this "
                            "turn did not emit a valid PATCH_SUMMARY. If this is a "
                            "candidate fix, use the next command for the smallest "
                            "focused verification. If that check passes, emit "
                            "PATCH_SUMMARY with the exact command/result and "
                            "`finish done` immediately. If it fails, emit FAIL and "
                            "continue from that concrete failure."
                        )
                        if isinstance(obs_next, dict):
                            obs_next = dict(obs_next)
                            obs_next["output"] = str(obs_next.get("output", "")) + nudge
                            obs_next["source_diff_checkpoint"] = True

                if (
                    patch_ready_auto_finish_after is not None
                    and patch_ready_step is not None
                    and patch_ready_enabled
                    and not done
                ):
                    if (
                        current_step - patch_ready_step
                    ) >= int(patch_ready_auto_finish_after):
                        live_source_files = list(repo_state.source_files)
                        if not live_source_files:
                            logger.info(
                                "[SWEBenchImplementerRunner] clearing patch-ready checkpoint: "
                                "source diffs disappeared before auto-finish"
                            )
                            patch_ready_step = None
                            patch_ready_summary = ""
                            patch_ready_files = []
                        else:
                            patch_ready_files = live_source_files
                            if patch_ready_note_block:
                                logger.info(
                                    "[SWEBenchImplementerRunner] patch-ready auto-finish blocked: "
                                    f"{patch_ready_note_block[:200]}"
                                )
                            else:
                                msg = (
                                    "Patch-ready checkpoint persisted for "
                                    f"{current_step - patch_ready_step} steps after a valid "
                                    "PATCH_SUMMARY with source diffs. Returning candidate to "
                                    "PlannerAgent instead of continuing exploration. "
                                    f"Files: {', '.join(patch_ready_files[:8])}. "
                                    f"Summary: {patch_ready_summary}"
                                )
                                auto_finish_result = {
                                    "status": "partial",
                                    "patch_ready_auto_finish": True,
                                    "source_files": patch_ready_files[:8],
                                    "patch_summary": patch_ready_summary,
                                    "message": msg,
                                    "completed": [],
                                    "issues": [
                                        "patch_ready_candidate: runner synthesized a "
                                        "partial candidate handoff after grace-period "
                                        "verification; ImplementerAgent did not explicitly call finish."
                                    ],
                                }

                step_record = StepRecord(
                    observation=obs,
                    action=action,
                    reward=reward,
                    raw_response=raw_response,
                    done=done,
                    info=step_info,
                    raw_input=raw_input,
                )
                history.append(step_record)
                total_reward += reward
                obs = obs_next

                if (
                    is_protocol_error
                    and protocol_error_count >= MAX_UNCHARGED_PROTOCOL_RETRIES
                ):
                    protocol_retries_exhausted = True
                    logger.warning(
                        "[SWEBenchImplementerRunner] command protocol retry limit "
                        f"reached ({MAX_UNCHARGED_PROTOCOL_RETRIES}); returning partial "
                        "handoff without charging execution steps"
                    )
                    break

                if auto_finish_result is not None:
                    history.append(StepRecord(
                        observation={
                            "message": "patch_ready_auto_finish",
                            "output": auto_finish_result["message"],
                            "current_step": len(history) + 1,
                            "max_steps": max_steps,
                        },
                        action={"action": "patch_ready_auto_finish", "params": {}},
                        reward=0.0,
                        raw_response="",
                        done=True,
                        info={
                            "finished": True,
                            "patch_ready_auto_finish": True,
                            "finish_result": auto_finish_result,
                        },
                        raw_input=None,
                    ))
                    logger.info(
                        "[SWEBenchImplementerRunner] patch-ready auto-finish after "
                        f"step {current_step}; files={patch_ready_files[:8]}"
                    )
                    break

                if done:
                    break

            if history and not history[-1].done and protocol_retries_exhausted:
                msg = (
                    "Command protocol retry limit reached after "
                    f"{protocol_error_count} malformed response(s); no invalid command "
                    "was executed and those retries did not consume the branch execution "
                    "step budget."
                )
                finish_result = {
                    "status": "partial",
                    "message": msg,
                    "completed": [],
                    "issues": [
                        "command_protocol_errors: Worker repeatedly emitted an unsupported "
                        "or malformed COMMAND. Repository edits are preserved."
                    ],
                }
                history.append(StepRecord(
                    observation={
                        "message": "protocol_retries_exhausted",
                        "output": msg,
                        "current_step": interaction_steps,
                        "max_steps": max_steps,
                    },
                    action={"action": "protocol_retries_exhausted", "params": {}},
                    reward=0.0,
                    raw_response="",
                    done=True,
                    info={
                        "finished": True,
                        "protocol_retries_exhausted": True,
                        "finish_result": finish_result,
                    },
                    raw_input=None,
                ))
            elif history and not history[-1].done:
                last = history[-1]
                last_sig = _action_signature(last.action)
                last_obs = obs
                if isinstance(last_obs, dict):
                    obs_tail = str(last_obs.get("output", "") or last_obs.get("message", ""))[-400:]
                else:
                    obs_tail = ("" if last_obs is None else str(last_obs))[-400:]
                msg = (
                    f"Reached max_steps ({max_steps}) without an explicit finish. "
                    f"Last action: {last_sig[:160]}. Last observation tail: {obs_tail}"
                )
                if patch_summary_channel_enabled and latest_valid_patch_summary:
                    if patch_summary_finish_handoff_enabled:
                        msg += f" Latest PATCH_SUMMARY: {latest_valid_patch_summary}"
                finish_result = {
                    "status": "partial",
                    "message": msg,
                    "completed": [],
                    "issues": [
                        "max_steps_exhausted: ImplementerAgent did not call finish; current "
                        "repo edits are preserved in the container for the next attempt."
                    ],
                }
                if (
                    patch_summary_finish_handoff_enabled
                    and patch_summary_channel_enabled
                    and latest_valid_patch_summary
                ):
                    finish_result["patch_summary"] = latest_valid_patch_summary
                history.append(StepRecord(
                    observation={"message": "max_steps_exhausted", "output": msg,
                                 "current_step": len(history) + 1, "max_steps": max_steps},
                    action={"action": "max_steps_exhausted", "params": {}},
                    reward=0.0,
                    raw_response="",
                    done=True,
                    info={"finished": True, "max_steps_exhausted": True,
                          "finish_result": finish_result},
                    raw_input=None,
                ))
                logger.info(
                    f"[SWEBenchImplementerRunner] max_steps ({max_steps}) exhausted without "
                    f"finish; appended deterministic partial handoff."
                )

            usage_summary = _usage_delta(usage_before, _usage_snapshot(agent))
            cost = usage_summary.get("total_cost", 0.0)
            input_t = usage_summary.get("total_input_tokens", 0)
            output_t = usage_summary.get("total_output_tokens", 0)
            patch_evidence = (
                _patch_evidence_from_repo_state(repo_state)
                if repo_state_tracker is not None
                else _patch_evidence_from_repo_state(
                    RepoState(inspection_error="repository state tracking disabled")
                )
            )
            final_handoff = {}
            if history:
                final_handoff = dict(history[-1].info.get("finish_result") or {})
            patch_summary = str(
                final_handoff.get("patch_summary") or latest_valid_patch_summary or ""
            )
            tests = [entry for entry in execution_log if entry.get("is_test")]
            checks = [
                entry for entry in execution_log if entry.get("is_verification")
            ]
            failed_checks = _unresolved_failed_checks(checks)
            passed_checks = [
                entry for entry in checks if entry.get("status") == "pass"
            ]
            patch_state = str(patch_evidence.get("patch_state") or "unknown")
            patch_valid = bool(patch_evidence.get("patch_valid", False))
            remaining = _patch_summary_field(patch_summary, "remaining")
            coverage = _completion_coverage(
                task_instruction=str(
                    getattr(agent, "current_instruction", "")
                    or getattr(agent, "task_instruction", "")
                ),
                patch_summary=patch_summary,
                passed_checks=passed_checks,
                failed_checks=failed_checks,
            )
            normalized_remaining = " ".join(remaining.lower().split())
            explicit_remaining = bool(
                remaining and normalized_remaining not in _NO_REMAINING_VALUES
            )
            if patch_state == "unknown" or not patch_valid:
                failure_type = "PATCH_INVALID"
                recommended_next_action = (
                    "remove transient artifacts or repair diff hygiene, then re-verify"
                )
            elif patch_state == "none":
                failure_type = "NO_PATCH"
                recommended_next_action = "produce the smallest evidence-backed source patch"
            elif failed_checks:
                latest_kind = str(failed_checks[-1].get("kind") or "check")
                failure_type = {
                    "build": "BUILD_FAIL",
                    "static": "STATIC_CHECK_FAIL",
                    "test": "TEST_FAIL",
                    "reproduction": "REPRODUCTION_FAIL",
                }.get(latest_kind, "VALIDATION_FAIL")
                recommended_next_action = (
                    f"fix the latest {latest_kind} failure and rerun that check"
                )
            elif not passed_checks:
                failure_type = "VERIFICATION_MISSING"
                recommended_next_action = (
                    "run the smallest focused behavioral, build, or static check"
                )
            elif explicit_remaining:
                failure_type = "REQUIREMENTS_REMAIN"
                recommended_next_action = (
                    "implement the explicitly remaining requirement, then re-verify"
                )
            elif not coverage["coverage_complete"]:
                failure_type = "COVERAGE_INCOMPLETE"
                missing_ids = ",".join(coverage["missing_requirement_ids"])
                recommended_next_action = (
                    "map every acceptance requirement to an actually run current-revision "
                    f"command/result; missing={missing_ids or 'explicit mapping'}"
                )
            else:
                failure_type = "READY"
                recommended_next_action = "submit the requirement-mapped verified patch"
            issues = final_handoff.get("issues") or []
            if isinstance(issues, str):
                issues = [issues]
            execution_evidence = {
                **patch_evidence,
                "patch_summary": patch_summary,
                **coverage,
                "requirements_covered": list(coverage["covered_requirement_ids"]),
                "requirements_remaining": (
                    [remaining] if explicit_remaining else []
                ) + list(coverage["missing_requirement_ids"]),
                "unmet_requirements": (
                    [remaining] if explicit_remaining else []
                ) + list(coverage["missing_requirement_ids"]),
                "commands_run": execution_log[-20:],
                "tests": tests[-8:],
                "checks": checks[-12:],
                "failed_checks": failed_checks[-6:],
                "passed_checks": passed_checks[-6:],
                "validation_status": (
                    "failed" if failed_checks
                    else "passed" if passed_checks
                    else "missing"
                ),
                "failure_type": failure_type,
                "blocker": "; ".join(str(issue) for issue in issues[:4]),
                "recommended_next_action": recommended_next_action,
                "steps_used": interaction_steps,
            }
            result = LevelResult(
                model=usage_summary.get("model", ""),
                total_reward=total_reward,
                steps=model_turns,
                done=history[-1].done if history else False,
                trace=history,
                cost=cost,
                input_tokens=input_t,
                output_tokens=output_t,
                error_count=(
                    protocol_error_count
                    + timeout_error_count
                    + int(usage_summary.get("length_exhaustion_count", 0) or 0)
                ),
                implementer_steps_total=interaction_steps,
                execution_evidence=execution_evidence,
            )
            logger.info(f"[SWEBenchImplementerRunner] ImplementerAgent completed: steps={result.steps}, reward={result.total_reward}")
            return result

        except Exception as e:
            logger.error(f"[SWEBenchImplementerRunner] ImplementerAgent execution failed: {e}", exc_info=True)
            # DelegateTaskTool uses this to settle the caller's shared step
            # budget even when the agent fails after one or more real turns.
            setattr(e, "implementer_steps_total", interaction_steps)
            raise
