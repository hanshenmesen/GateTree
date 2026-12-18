"""
SWE-bench local agent.
"""
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import Field

from base.agent.base_agent import BaseAgent
from base.agent.memory import Memory, truncate_middle
from base.engine.logs import logger, LogLevel
from base.runtime.env import BasicInfo
from src.prompts.note_rules import NOTE_RULES_BLOCK  # noqa: F401 (kept for verifier reference + re-export)
from src.prompts.swebench_local import (  # noqa: F401 (re-exported for backward compat)
    IMPLEMENTER_PROTOCOL_END_MARKER,
    SHARED_LESSONS_GUIDANCE,
    SWEBENCH_IMPLEMENTER_PROMPT,
    build_implementer_prompt,
)
from src.shared_lessons import VALID_TYPES as LESSON_TYPES, parse_note_body

PATCH_CLEAN_DELAY_STEPS = 8
_PROTOCOL_REASONING_MAX_CHARS = 4000
_PROTOCOL_HISTORY_MAX_CHARS = 12000
_PROTOCOL_MAX_PERIOD = 64
_PROTOCOL_SECTION_PATTERN = (
    r"DISCUSSION|NOTE|COMMAND|OUTPUT|"
    + re.escape(IMPLEMENTER_PROTOCOL_END_MARKER)
)
_PEER_PATCH_LINE_RE = re.compile(
    r"^\[(?P<threads>[^\]]+)/PATCH_SUMMARY[^\]]*\]\s+"
    r"(?P<content>.*?)(?:\s+\[status=(?P<status>[^\]]+)\])?\s*$"
)

_MULTILINE_COMMAND_TERMINATORS = {
    "str_replace": ">>>>>>> REPLACE",
    "create": "end_of_create",
    "edit": "end_of_edit",
    "insert": "end_of_insert",
}
_GLUED_PROTOCOL_SUFFIX_RE = re.compile(
    rf"(?<=\S)(?:{_PROTOCOL_SECTION_PATTERN})$",
    re.IGNORECASE,
)
_GLUED_SECTION_HEADER_RE = re.compile(
    rf"(?im)(?<=\S)({_PROTOCOL_SECTION_PATTERN})[ \t]*(?=\r?$)"
)
_TOOL_MARKUP_RE = re.compile(r"</?(?:arg_value|tool_call|function_calls?)\b[^>]*>", re.IGNORECASE)
_GLUED_REASONING_SUFFIX_RE = re.compile(
    r"(?<=[A-Za-z0-9_./])(?:I need to|I should|We need to|We should|Now I|Next I|Let's)\b"
)
_SECTION_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?(?:<tool_call>)?[ \t]*"
    rf"({_PROTOCOL_SECTION_PATTERN})[ \t]*"
    r"(?:</tool_call>|[⟩>:：])?(?:\*\*)?[ \t]*$"
)
_SHELL_HEREDOC_RE = re.compile(
    r"(?:^|\s)\d*<<-?\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?(?:\s|$)"
)
_FINISH_COMMAND_PREFIX_RE = re.compile(r"^finish(?:[ \t]|$)", re.IGNORECASE)
_FINISH_COMMAND_RE = re.compile(
    r"^finish[ \t]+(?P<status>done|partial)"
    r"(?:[ \t]+(?P<message>.*))?$",
    re.IGNORECASE,
)


def _collapse_exact_duplicate(value: str) -> str:
    """Recover a single-line command duplicated byte-for-byte by the model."""
    if "\n" in value or len(value) % 2:
        return value
    midpoint = len(value) // 2
    return value[:midpoint] if value[:midpoint] == value[midpoint:] else value


def _clean_command_line(value: str) -> str:
    """Remove framework-protocol spillover without rewriting shell syntax."""
    line = value.strip()
    markup = _TOOL_MARKUP_RE.search(line)
    if markup is not None:
        line = line[:markup.start()].rstrip()
    reasoning = _GLUED_REASONING_SUFFIX_RE.search(line)
    if reasoning is not None:
        line = line[:reasoning.start()].rstrip()
    line = _GLUED_PROTOCOL_SUFFIX_RE.sub("", line).rstrip()
    return _collapse_exact_duplicate(line)


def _extract_command(raw_command: str) -> str:
    lines = raw_command.splitlines()
    for idx, raw_line in enumerate(lines):
        first_line = _clean_command_line(raw_line)
        if not first_line or first_line.startswith(("#", "(")):
            continue

        verb = first_line.split(maxsplit=1)[0].lower()
        terminator = _MULTILINE_COMMAND_TERMINATORS.get(verb)
        if terminator is None:
            return first_line

        clean_lines = [first_line]
        found_terminator = False
        for continuation in lines[idx + 1:]:
            stripped = continuation.strip()
            if re.fullmatch(
                rf"(?:{_PROTOCOL_SECTION_PATTERN})",
                stripped,
                re.IGNORECASE,
            ):
                break
            clean_lines.append(continuation.rstrip())
            if stripped == terminator:
                found_terminator = True
                break
        return "\n".join(clean_lines).strip() if found_terminator else ""
    return ""


def _contains_unsupported_shell_heredoc(raw_command: str) -> bool:
    """Reject shell heredocs without rejecting heredoc text inside ACI file bodies."""
    for raw_line in raw_command.splitlines():
        first_line = _clean_command_line(raw_line)
        if not first_line or first_line.startswith(("#", "(")):
            continue
        verb = first_line.split(maxsplit=1)[0].lower()
        return (
            verb not in _MULTILINE_COMMAND_TERMINATORS
            and _SHELL_HEREDOC_RE.search(first_line) is not None
        )
    return False


def _normalize_section_headers(response: str) -> str:
    """Normalize headings while preserving multiline ACI command payloads."""
    normalized = _SECTION_HEADER_RE.sub(
        lambda match: match.group(1).upper(),
        response,
    )
    output: List[str] = []
    expecting_command_line = False
    multiline_terminator: Optional[str] = None
    for line in normalized.splitlines():
        stripped = line.strip()
        if multiline_terminator is not None:
            output.append(line)
            if stripped == multiline_terminator:
                multiline_terminator = None
            continue

        if re.fullmatch(
            rf"(?:{_PROTOCOL_SECTION_PATTERN})",
            stripped,
            re.IGNORECASE,
        ):
            header = stripped.upper()
            output.append(header)
            expecting_command_line = header == "COMMAND"
            continue

        # Some models glue a protocol heading to the preceding sentence, e.g.
        # ``I'll inspect first.COMMAND``.  Recover that boundary anywhere
        # outside a multiline ACI payload; without this, a fully usable command
        # is discarded and the Worker burns another LLM retry.
        glued = _GLUED_SECTION_HEADER_RE.search(line)
        if glued is not None:
            prefix = line[:glued.start()].rstrip()
            if prefix:
                output.append(prefix)
            header = glued.group(1).upper()
            output.append(header)
            expecting_command_line = header == "COMMAND"
            continue

        if expecting_command_line and stripped and not stripped.startswith(("#", "(")):
            first_line = _clean_command_line(line)
            if first_line:
                verb = first_line.split(maxsplit=1)[0].lower()
                multiline_terminator = _MULTILINE_COMMAND_TERMINATORS.get(verb)
            expecting_command_line = False

        output.append(line)
    return "\n".join(output)

def _peer_patch_checkpoint_from_block(block: str, viewer_thread_id: int) -> str:
    """
    Return a compact peer patch checkpoint for the local observation.
    """
    if "/PATCH_SUMMARY" not in (block or ""):
        return ""
    viewer = f"t{int(viewer_thread_id)}"
    candidates = []
    for raw_line in str(block).splitlines():
        line = raw_line.strip()
        if "/PATCH_SUMMARY" not in line:
            continue
        match = _PEER_PATCH_LINE_RE.match(line)
        if not match:
            continue
        writers = {
            part.strip()
            for part in match.group("threads").split(",")
            if part.strip()
        }
        if writers and writers == {viewer}:
            continue
        status = (match.group("status") or "").lower()
        if "final" not in status and "verified" not in status:
            continue
        priority = (
            0 if ("final" in status and "verified" in status)
            else 1 if "verified" in status
            else 2
        )
        content = " ".join(match.group("content").split())
        if len(content) > 420:
            content = content[:420].rstrip()
        candidates.append((priority, content, status))
    if not candidates:
        return ""
    _, content, status = min(candidates, key=lambda item: item[0])
    return (
        "A peer has a finalized/verified candidate patch. Keep your own "
        "container independent, but before broad exploration, verify it, refine "
        "it minimally, or reject it with a concrete failed command/result. "
        f"Candidate: {content} [status={status}]"
    )

def _command_comparison_key(command: str) -> str:
    """Return an exact comparison key without changing quoted payload semantics."""
    return str(command or "")


def _collapse_repeated_command_sequence(
    commands: List[str],
) -> Tuple[List[str], int]:
    """Collapse complete or partial repetitions of one bounded command cycle.

    A looping model often emits ``A,B,C,A,B,C,A`` until its token limit.  The
    old guard recognized only two identical halves.  This finds the shortest
    exact period, including a final partial cycle, while preserving the first
    executable occurrence byte-for-byte.
    """
    if len(commands) < 2:
        return list(commands), 0

    keys = [_command_comparison_key(command) for command in commands]
    max_period = min(len(commands) // 2, _PROTOCOL_MAX_PERIOD)
    for period in range(1, max_period + 1):
        if all(keys[index] == keys[index % period] for index in range(period, len(keys))):
            return list(commands[:period]), len(commands) - period

    compacted = [commands[0]]
    for command, key in zip(commands[1:], keys[1:]):
        if key == _command_comparison_key(compacted[-1]):
            continue
        compacted.append(command)
    return compacted, len(commands) - len(compacted)


def _guard_command_sequence(
    commands: List[str],
    *,
    max_commands: int,
) -> Tuple[List[str], int, List[str]]:
    """Return a safe, stable prefix plus explicit anomaly telemetry."""
    original_count = len(commands)
    bounded_prefix = list(commands[:max_commands])
    compacted, deduplicated = _collapse_repeated_command_sequence(bounded_prefix)
    reasons: List[str] = []
    if deduplicated:
        reasons.append("repeated_sequence")

    if original_count > max_commands:
        reasons.append("overflow")
        # An overflow is already outside the declared protocol.  Keep the
        # first occurrence of each exact action *within the admitted prefix*.
        # Never promote a later command across the execution boundary.
        unique: List[str] = []
        seen = set()
        for command in compacted:
            key = _command_comparison_key(command)
            if key in seen:
                deduplicated += 1
                continue
            seen.add(key)
            unique.append(command)
        compacted = unique
        if deduplicated and "repeated_sequence" not in reasons:
            reasons.append("repeated_sequence")

    return compacted, deduplicated, reasons


def _compact_protocol_response_for_history(
    response: str,
    action: Dict[str, Any],
    *,
    max_chars: int = _PROTOCOL_HISTORY_MAX_CHARS,
) -> str:
    """Bound anomalous protocol output without discarding audit identity."""
    raw = str(response or "")
    params = action.get("params") or {}
    guarded = bool(
        isinstance(params, dict) and params.get("protocol_guard_triggered")
    )
    if not guarded and not (action.get("action") == "error" and len(raw) > max_chars):
        return raw

    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()
    summary = truncate_middle(str(action), max(1000, max_chars - 300))
    return (
        "[PROTOCOL_GUARD compacted anomalous model response]\n"
        f"raw_chars={len(raw)} sha256={digest}\n"
        f"parsed_action={summary}"
    )


def _collapse_duplicated_command_sequence(commands: List[str]) -> List[str]:
    """Backward-compatible view of the generalized repetition guard."""
    return _collapse_repeated_command_sequence(commands)[0]


def parse_implementer_response(response: str, *, max_commands: int = 16) -> Dict[str, Any]:
    """
    Parse ImplementerAgent response to extract DISCUSSION, NOTE, and COMMAND.
    """
    discussion = ""
    commands: List[str] = []
    notes: list = []
    max_commands = max(1, int(max_commands))
    dropped_malformed_commands = 0
    response = _normalize_section_headers(response)
    response = re.split(
        rf"(?im)^[ \t]*{re.escape(IMPLEMENTER_PROTOCOL_END_MARKER)}[ \t]*$",
        response,
        maxsplit=1,
    )[0]

    # Pattern for DISCUSSION section
    discussion_match = re.search(
        r'DISCUSSION\s*\n(.*?)(?=\nNOTE\s*\n|\nCOMMAND\s*\n|\Z)',
        response,
        re.DOTALL | re.IGNORECASE
    )
    if discussion_match:
        discussion = str(truncate_middle(
            discussion_match.group(1).strip(),
            _PROTOCOL_REASONING_MAX_CHARS,
        ))

    note_match = re.search(
        r'\bNOTE\s*\n(.*?)(?=\nCOMMAND\s*\n|\Z)',
        response,
        re.DOTALL | re.IGNORECASE,
    )
    if note_match is not None:
        notes = parse_note_body(note_match.group(1))

    # Extract only the command payload. Models occasionally duplicate their
    # response or leak tool/protocol markers onto the command line; recover the
    # unambiguous prefix and never pass those markers to the environment.
    command_matches = re.finditer(
        r'^COMMAND\s*\n(.*?)(?=^(?:DISCUSSION|NOTE|COMMAND|OUTPUT)\s*$|\Z)',
        response,
        re.DOTALL | re.IGNORECASE | re.MULTILINE,
    )
    for command_match in command_matches:
        raw_command = command_match.group(1).strip()
        if _contains_unsupported_shell_heredoc(raw_command):
            if len(commands) >= max_commands:
                dropped_malformed_commands += 1
                continue
            return {
                "action": "error",
                "params": {
                    "message": (
                        "Shell heredoc syntax (<<EOF) is unsupported by the command-block "
                        "protocol. Use the ACI create/str_replace/edit command for multiline "
                        "content, or use a single-line shell command."
                    ),
                    "error_type": "command_protocol",
                },
                "reasoning": discussion,
                "notes": notes,
            }
        command = _extract_command(raw_command)
        if not command:
            if len(commands) >= max_commands:
                dropped_malformed_commands += 1
                continue
            return {
                "action": "error",
                "params": {
                    "message": "Could not parse a valid command from a COMMAND block",
                    "error_type": "command_protocol",
                },
                "reasoning": discussion,
                "notes": notes,
            }
        commands.append(command)

    received_command_count = len(commands) + dropped_malformed_commands
    commands, deduplicated_command_count, protocol_guard_reasons = (
        _guard_command_sequence(commands, max_commands=max_commands)
    )
    if dropped_malformed_commands:
        protocol_guard_reasons.append("malformed_overflow")
    protocol_guard_reasons = list(dict.fromkeys(protocol_guard_reasons))
    truncated_command_count = max(0, received_command_count - len(commands))

    control_commands = [
        command for command in commands
        if command.lower() == "submit" or _FINISH_COMMAND_PREFIX_RE.match(command)
    ]
    if len(commands) > 1 and control_commands:
        return {
            "action": "error",
            "params": {
                "message": (
                    "finish/submit must be the only COMMAND block in a response; "
                    "do not mix control actions with executable commands"
                ),
                "error_type": "command_protocol",
            },
            "reasoning": discussion,
            "notes": notes,
        }

    def _command_params(**payload: Any) -> Dict[str, Any]:
        if truncated_command_count:
            payload.update({
                "truncated_command_count": truncated_command_count,
                "received_command_count": received_command_count,
            })
        if protocol_guard_reasons:
            payload.update({
                "protocol_guard_triggered": True,
                "protocol_guard_reasons": protocol_guard_reasons,
                "deduplicated_command_count": deduplicated_command_count,
            })
        return payload

    command = commands[0] if len(commands) == 1 else ""

    # Handle finish command (ImplementerAgent specific) explicitly in-command.
    # Format: finish <status> <message>
    # status: done | partial
    if _FINISH_COMMAND_PREFIX_RE.match(command):
        finish_command = _FINISH_COMMAND_RE.fullmatch(command)
        if finish_command is None:
            return {
                "action": "error",
                "params": {
                    "message": "finish must use exactly: finish <done|partial> <message>",
                    "error_type": "command_protocol",
                },
                "reasoning": discussion,
                "notes": notes,
            }
        status = finish_command.group("status").lower()
        message = (finish_command.group("message") or "").strip() or discussion

        return {
            "action": "finish",
            "params": _command_params(**{
                "status": status,
                "message": message,
            }),
            "reasoning": discussion,
            "notes": notes,
        }

    # If command is missing but the model still emits a top-level finish, keep
    # the executor deterministic instead of failing command parsing.
    finish_match = None
    if not commands:
        finish_match = re.search(
            r"(?im)^\s*finish\s+(done|partial)(?:\s+([^\r\n]*))?\s*$",
            response,
        )
    if finish_match is not None:
        status = finish_match.group(1).lower()
        message = finish_match.group(2).strip() or discussion
        return {
            "action": "finish",
            "params": _command_params(**{
                "status": status,
                "message": message,
            }),
            "reasoning": discussion,
            "notes": notes,
        }

    # Handle submit command (should not be used by ImplementerAgent, convert to finish)
    if command.lower() == 'submit':
        return {
            "action": "finish",
            "params": _command_params(**{
                "status": "done",
                "message": "ImplementerAgent attempted to submit - converting to finish",
            }),
            "reasoning": discussion,
            "notes": notes,
        }

    # Regular ACI or bash command - use aci_command like Baseline
    if len(commands) > 1:
        return {
            "action": "aci_command_batch",
            "params": _command_params(commands=commands),
            "reasoning": discussion,
            "notes": notes,
        }

    if command:
        return {
            "action": "aci_command",
            "params": _command_params(command=command),
            "reasoning": discussion,
            "notes": notes,
        }

    return {
        "action": "error",
        "params": {"message": "Could not parse a valid COMMAND section"},
        "reasoning": str(truncate_middle(response, _PROTOCOL_REASONING_MAX_CHARS)),
        "notes": notes,
    }

class SWEBenchImplementerAgent(BaseAgent):
    """
    ImplementerAgent for SWE-bench.

    Uses DISCUSSION + COMMAND format (same as baseline SWEAgent),
    with 'finish' command for reporting back to PlannerAgent.
    """
    name: str = Field(default="SWEBenchImplementerAgent")
    description: str = Field(default="ImplementerAgent for SWE-bench with ACI tools")

    # Task context from PlannerAgent
    task_instruction: str = Field(default="")
    context: str = Field(default="")
    original_question: str = Field(default="")

    current_instruction: str = Field(default="")
    command_docs: str = Field(default="")
    state_info: str = Field(default="(Open file: n/a) (Current directory: /testbed)")
    memory: Optional[Memory] = Field(default=None)

    thread_id: int = Field(default=0)
    branch_id: str = Field(default="conservative")
    worker_profile: str = Field(default="standard")
    delegation_id: int = Field(default=0)
    shared_lessons: Optional[Any] = Field(default=None)
    # shared-lessons render window (tokens), from config.
    shared_lessons_window_tokens: int = Field(default=1000)
    shared_lessons_render_mode: str = Field(default="full")
    peer_patch_checkpoint_enabled: bool = Field(default=False)
    implementer_fast_finish_prompt_enabled: bool = Field(default=True)
    peer_patch_protocol_enabled: bool = Field(default=False)
    patch_summary_timing_rule_enabled: bool = Field(default=False)
    implementer_strategy_prompt_enabled: bool = Field(default=False)
    prompt_cache_static_layout: bool = Field(default=False)
    prompt_cache_min_prefix_chars: int = Field(default=16000)
    max_commands_per_turn: int = Field(default=16)
    implementer_max_tokens: Optional[int] = Field(default=None)
    pending_resume_notice: str = Field(default="")
    shared_lessons_block: str = Field(default="")

    class Config:
        arbitrary_types_allowed = True

    def reset(self, env_info: BasicInfo) -> None:
        """Reset agent state for new task."""
        if self.memory is None:
            self.memory = Memory(llm=self.llm, max_memory=8, max_obs_chars=2000)
        else:
            self.memory.clear()

        # Use task_instruction if set by PlannerAgent, otherwise use env instruction
        self.current_instruction = self.task_instruction or env_info.instruction
        self.command_docs = env_info.meta_data.get("command_docs", env_info.action_space)
        self.state_info = "(Open file: n/a) (Current directory: /testbed)"

        # Store original question for reference
        if not self.original_question:
            self.original_question = env_info.instruction

        logger.info(f"[SWEBenchImplementerAgent] Reset for task")

    def resume(self, env_info: BasicInfo) -> None:
        """Refresh environment metadata without clearing branch-local memory."""
        self.current_instruction = self.task_instruction or env_info.instruction
        self.command_docs = env_info.meta_data.get("command_docs", env_info.action_space)
        self.state_info = "(Open file: n/a) (Current directory: /testbed)"
        logger.info(
            f"[SWEBenchImplementerAgent] Resuming persistent Worker for delegation "
            f"{self.delegation_id}"
        )

    def parse_action(self, resp: str) -> Dict[str, Any]:
        """Parse LLM response using DISCUSSION + COMMAND format."""
        return parse_implementer_response(
            resp,
            max_commands=self.max_commands_per_turn,
        )

    def _get_memory(self) -> str:
        """Get formatted memory context."""
        if self.memory:
            return self.memory.as_text()
        return "No previous observations."

    def _profile_prompt(self, prompt: str, current_step: int) -> None:
        """Measurement-only: if env SL_PROMPT_PROFILE is set to a path, append a JSONL
        record of the prompt's per-section char counts (split on '==== X ====' headers)
        so we can see the module distribution + max_len. No-op when the env is unset."""
        import os
        path = os.environ.get("SL_PROMPT_PROFILE")
        if not path:
            return
        try:
            import json, re
            parts = re.split(r'(?m)^==== (.+?) ====\s*$', prompt)
            sections = {"_preamble": len(parts[0])}
            for i in range(1, len(parts), 2):
                name = parts[i].strip()
                body = parts[i + 1] if i + 1 < len(parts) else ""
                sections[name] = sections.get(name, 0) + len(body)
            rec = {"thread": self.thread_id, "step": current_step,
                   "total_chars": len(prompt), "sections": sections}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    async def step(self, observation: Any, history: Any, current_step: int = 1, max_steps: int = 50) -> tuple:
        """Execute one step of the agent loop.

        Returns:
            tuple: (action, raw_response, raw_input_prompt)
        """
        # Format observation
        if isinstance(observation, dict):
            obs_str = observation.get("output", str(observation))
            if "state_info" in observation:
                self.state_info = observation["state_info"]
        else:
            obs_str = str(observation)

        obs_str = truncate_middle(obs_str, 16000)

        if self.shared_lessons is not None:
            try:
                if hasattr(self.shared_lessons, "render_for"):
                    self.shared_lessons_block = await self.shared_lessons.render_for(
                        role="worker",
                        thread_id=self.thread_id,
                        branch_id=self.branch_id,
                        current_task=self.current_instruction,
                        window_tokens=self.shared_lessons_window_tokens,
                        phase="implementation",
                        recipient_id=f"worker:t{self.thread_id}:d{self.delegation_id}",
                        delivery_mode="delta",
                        include_tasks=False,
                    )
                elif self.shared_lessons_render_mode == "patch_selective_unfold":
                    self.shared_lessons_block = await self.shared_lessons.render_patch_selective_unfold()
                elif self.shared_lessons_render_mode in (
                    "peer_digest",
                    "patch_digest",
                    "patch_fail_digest",
                    "patch_evidence_digest",
                    "patch_digest_local_only",
                    "patch_clean_local_only",
                    "patch_clean_delayed_local",
                ):
                    if self.shared_lessons_render_mode in (
                        "patch_digest",
                        "patch_digest_local_only",
                        "patch_clean_local_only",
                        "patch_clean_delayed_local",
                    ):
                        allowed_types = ("PATCH_SUMMARY",)
                    elif self.shared_lessons_render_mode == "patch_fail_digest":
                        allowed_types = ("PATCH_SUMMARY", "FAIL")
                    elif self.shared_lessons_render_mode == "patch_evidence_digest":
                        allowed_types = ("PATCH_SUMMARY", "OBSERVED", "FACT")
                    else:
                        allowed_types = None
                    if (
                        self.shared_lessons_render_mode == "patch_clean_delayed_local"
                        and current_step < PATCH_CLEAN_DELAY_STEPS
                    ):
                        self.shared_lessons_block = "(no peer shared lessons yet)"
                    else:
                        self.shared_lessons_block = await self.shared_lessons.render_peer_digest(
                            window_tokens=self.shared_lessons_window_tokens,
                            viewer_thread_id=self.thread_id,
                            allowed_types=allowed_types,
                            fail_requires_finalized_patch=(
                                self.shared_lessons_render_mode == "patch_fail_digest"
                            ),
                            patch_requires_no_fail=(
                                self.shared_lessons_render_mode in (
                                    "patch_clean_local_only",
                                    "patch_clean_delayed_local",
                                )
                            ),
                        )
                else:
                    self.shared_lessons_block = await self.shared_lessons.render(
                        window_tokens=self.shared_lessons_window_tokens,
                        viewer_thread_id=self.thread_id,
                        viewer_delegation_id=self.delegation_id,
                        self_policy="demote_current",
                    )
            except Exception as e:
                logger.warning(f"[SWEBenchImplementerAgent] shared_lessons render failed: {e}")
                self.shared_lessons_block = ""

        if self.peer_patch_checkpoint_enabled:
            peer_patch_checkpoint = _peer_patch_checkpoint_from_block(
                self.shared_lessons_block,
                self.thread_id,
            )
            if peer_patch_checkpoint:
                obs_str = (
                    f"{obs_str}\n\nPEER_PATCH_CHECKPOINT:\n"
                    f"{peer_patch_checkpoint}"
                )

        strategy_prefix = ""
        if self.implementer_strategy_prompt_enabled:
            try:
                from src.prompts.swebench_global import worker_strategy_prompt
                strategy_prefix = worker_strategy_prompt(self.worker_profile)
            except Exception:
                strategy_prefix = ""

        prompt = build_implementer_prompt(
            task_instruction=self.current_instruction,
            context=self.context,
            command_docs=self.command_docs,
            state_info=self.state_info,
            memory=self._get_memory(),
            observation=obs_str,
            current_step=current_step,
            max_steps=max_steps,
            shared_lessons_block=self.shared_lessons_block,
            thread_id=self.thread_id,
            cache_static_prefix_layout=self.prompt_cache_static_layout,
            cache_static_prefix_min_chars=self.prompt_cache_min_prefix_chars,
            implementer_fast_finish_prompt_enabled=self.implementer_fast_finish_prompt_enabled,
            peer_patch_protocol_enabled=self.peer_patch_protocol_enabled,
            patch_summary_timing_rule_enabled=self.patch_summary_timing_rule_enabled,
            strategy_prefix=strategy_prefix,
            max_commands_per_turn=self.max_commands_per_turn,
        )
        self._profile_prompt(prompt, current_step)  # env-gated (SL_PROMPT_PROFILE); no-op otherwise

        logger.log_payload(
            LogLevel.INFO,
            f"SWEBenchImplementerAgent Step {current_step} Input",
            prompt,
        )

        try:
            resp = await self.llm(
                prompt,
                max_tokens=self.implementer_max_tokens,
                stop=[f"\n{IMPLEMENTER_PROTOCOL_END_MARKER}"],
            )
        except Exception as e:
            logger.error(f"[SWEBenchImplementerAgent] LLM call failed: {e}")
            resp = (
                "DISCUSSION\nLLM call failed, returning control to Planner.\n"
                "COMMAND\nfinish partial LLM call failed"
            )

        action = self.parse_action(resp)
        logger.agent_action(f"[SWEBenchImplementerAgent] Action: {action}")
        history_response = _compact_protocol_response_for_history(resp, action)

        reasoning = action.get("reasoning", "")

        if self.memory:
            await self.memory.add_memory(
                obs=obs_str,
                action=action,
                thinking=reasoning,
                raw_response=history_response,
            )

        return action, history_response, prompt

    async def run(self, request: Optional[str] = None) -> str:
        """Main run method (not used in benchmark loop)."""
        return ""


# Public framework terminology. Keep the old class name as a compatibility alias.
SWEBenchWorkerAgent = SWEBenchImplementerAgent
