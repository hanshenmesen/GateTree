"""PlannerAgent: orchestrates ImplementerAgents via tool calls."""
from __future__ import annotations

import asyncio
import json
import hashlib
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional

from pydantic import Field

from base.agent.base_agent import BaseAgent
from base.engine.async_llm import constrain_task_llm_timeout
from base.engine.logs import logger, LogLevel
from base.runtime.env import BasicInfo
from src.common.utils import parse_json_response, indent_text
from src.gate.control import DirectiveAction
from src.planning import AdaptivePlanState, ErrorCategory, PlanProposal
from src.repo_state import inspect_repo_patch, submission_block_reason


def _with_acceptance_checklist(
    instruction: str,
    plan: Mapping[str, Any],
    *,
    limit: int = 2600,
) -> str:
    """Attach stable requirement IDs without depending on benchmark semantics."""
    criteria = [
        " ".join(str(item or "").split())
        for item in (plan.get("success_criteria") or ())
        if " ".join(str(item or "").split())
    ][:8]
    if not criteria or "=== ACCEPTANCE CHECKLIST ===" in str(instruction):
        return str(instruction)[:limit]

    checklist = ["=== ACCEPTANCE CHECKLIST ==="]
    checklist.extend(f"R{index}: {criterion}" for index, criterion in enumerate(criteria, 1))
    checklist.extend([
        "Keep these IDs stable across implementation and verification.",
        "PATCH_SUMMARY must use covered=R1,... and evidence=R1:<actual command/result>; ...",
        "Use remaining=none only when every listed ID has current-revision behavioral evidence.",
    ])
    suffix = "\n" + "\n".join(checklist)
    prefix_limit = max(0, int(limit) - len(suffix))
    return f"{str(instruction)[:prefix_limit].rstrip()}{suffix}"[:limit]

class PlannerStepTimeoutExhausted(TimeoutError):
    """Raised after one Planner LLM attempt exhausts its timeout retries."""


class PlannerAgent(BaseAgent):
    """Orchestrator that delegates tasks to ImplementerAgents."""

    name: str = Field(default="PlannerAgent")
    description: str = Field(default="Multi-agent orchestrator")

    tools: List[Any] = Field(default_factory=list)
    prompt_builder: Optional[Any] = Field(default=None)
    max_attempts: int = Field(default=7)

    instruction: str = Field(default="")
    meta: Dict[str, Any] = Field(default_factory=dict)
    attempt: int = Field(default=0)
    task_entries: List[Dict] = Field(default_factory=list)
    plan_state: AdaptivePlanState = Field(default_factory=AdaptivePlanState)

    thread_id: int = Field(default=0)
    branch_id: str = Field(default="conservative")
    n_threads: int = Field(default=1)
    shared_lessons: Optional[Any] = Field(default=None)
    shared_lessons_window_tokens: int = Field(default=2000)
    shared_lessons_render_mode: str = Field(default="full")
    planner_max_tokens: Optional[int] = Field(default=1200)
    prompt_cache_enabled: bool = Field(default=False)
    prompt_cache_min_prefix_chars: int = Field(default=8000)
    step_timeout: Optional[float] = Field(default=480)
    step_timeout_retries: int = Field(default=0)
    timeout_error_count: int = Field(default=0)
    probe_max_steps: int = Field(default=10)
    plan_regulator: Optional[Any] = Field(default=None)
    branch_manager: Optional[Any] = Field(default=None)
    require_current_revision_verification: bool = Field(default=False)

    mode_spec: Optional[Any] = Field(default=None)
    mode_name: Optional[str] = Field(default=None)
    allowed_actions: Optional[Any] = Field(default=None)
    decision_parser: Optional[Any] = Field(default=None)

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, **data):
        super().__init__(**data)
        if self.mode_spec is not None:
            spec = self.mode_spec
            if self.prompt_builder is None:
                self.prompt_builder = spec.prompt_builder
            self.decision_parser = spec.parser
            self.allowed_actions = spec.allowed_actions
            self.mode_name = spec.name
            if self.planner_max_tokens is None and spec.default_max_tokens is not None:
                self.planner_max_tokens = spec.default_max_tokens

    def reset(self, env_info: BasicInfo) -> None:
        self.instruction = env_info.instruction
        self.meta = env_info.meta_data or {}
        self.attempt = 0
        self.task_entries = []
        self.plan_state = AdaptivePlanState()
        self.timeout_error_count = 0

    def get_usage_cost(self) -> float:
        return self.llm.get_usage_summary().get("total_cost", 0.0)

    def _available_evidence_ids(self) -> set[str]:
        shared = self.shared_lessons
        if shared is None:
            return set()
        if hasattr(shared, "evidence_ids"):
            return set(shared.evidence_ids(branch_id=self.branch_id))
        return set()

    def observe_external_delegate_result(
        self,
        *,
        result: Mapping[str, Any],
        params: Mapping[str, Any],
        evidence_before: Iterable[str] = (),
        verdict_reason: str,
    ) -> None:
        """Fold a non-Planner Worker handoff into the normal adaptive state.

        Deterministic recovery paths may execute the Delegate tool after a
        Planner transport failure.  They still must update the same compact
        evidence state as an ordinary Planner-authored delegation; otherwise
        the next Planner turn can replay a stale plan.
        """

        available_after = self._available_evidence_ids()
        new_evidence = available_after.difference(
            str(item) for item in evidence_before
        )
        self.plan_state.observe_worker(
            result=result,
            plan_approved=False,
            verdict_reason=verdict_reason,
            new_evidence_ids=new_evidence,
            evidence_after=available_after,
        )
        self._update_task_entries("delegate_task", dict(params), dict(result))

    def _verification_ids(self, **selectors: Any) -> set[str]:
        shared = self.shared_lessons
        if shared is not None and hasattr(shared, "verification_ids"):
            selectors.setdefault("branch_id", self.branch_id)
            selectors.setdefault("local_only", True)
            try:
                return set(shared.verification_ids(**selectors))
            except TypeError:
                # Compatibility is observational only. SubmitTool still owns
                # the independent hard freshness check before final evaluation.
                return set(shared.verification_ids(
                    branch_id=self.branch_id,
                    local_only=True,
                ))
        return set()

    def _unresolved_validation_failure_ids(self, **selectors: Any) -> tuple[str, ...]:
        shared = self.shared_lessons
        if shared is None:
            return ()
        method = getattr(shared, "unresolved_validation_failure_ids", None)
        if method is None:
            method = getattr(shared, "unresolved_regression_failure_ids", None)
        if method is None:
            return ()
        selectors.setdefault("branch_id", self.branch_id)
        try:
            return tuple(method(**selectors))
        except TypeError:
            return tuple(method(branch_id=self.branch_id))

    def _latest_submission_handoff(
        self,
        patch: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return the newest Worker handoff for the current patch artifact."""
        fingerprint = str(
            patch.get("artifact_fingerprint") or patch.get("repo_revision") or ""
        )
        for entry in reversed(self.task_entries):
            evidence = dict(entry.get("execution_evidence") or {})
            evidence_fingerprint = str(
                evidence.get("artifact_fingerprint")
                or evidence.get("repo_revision")
                or ""
            )
            if (
                fingerprint
                and evidence_fingerprint
                and evidence_fingerprint != fingerprint
            ):
                continue
            finish = {
                "status": entry.get("status", "partial"),
                "message": entry.get("message", ""),
                "issues": list(entry.get("issues") or ()),
                "patch_summary": evidence.get("patch_summary", ""),
            }
            return finish, evidence
        return {}, {}

    async def _review_submit_with_semantic_gate(self) -> Any:
        """Ask the configured LLM Gate before deterministic submit repair."""
        shared = self.shared_lessons
        judge = getattr(shared, "judge_submission", None)
        if not callable(judge):
            return None
        submit_tool = next((tool for tool in self.tools if tool.name == "submit"), None)
        submit_env = getattr(submit_tool, "env", None)
        if submit_tool is None or submit_env is None:
            return None
        patch = await inspect_repo_patch(submit_env)
        finish, evidence = self._latest_submission_handoff(patch)
        judgment = await judge(
            current_task=self.instruction,
            branch_id=self.branch_id,
            patch=patch,
            finish_result=finish,
            execution_evidence=evidence,
        )
        return judgment

    def _evidence_metadata(self) -> Dict[str, Any]:
        shared = self.shared_lessons
        if shared is not None and hasattr(shared, "evidence_metadata"):
            return dict(shared.evidence_metadata(branch_id=self.branch_id))
        return {}

    def _control_mode(self) -> str:
        return str(getattr(self.shared_lessons, "control_mode", "off") or "off")

    @staticmethod
    def _context_version(evidence_ids: set[str]) -> str:
        payload = "\n".join(sorted(evidence_ids)).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def _plan_payload(self, decision: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(decision.get("plan") or {})
        payload["action"] = decision.get("action")
        payload["params"] = decision.get("params", {})
        return payload

    @staticmethod
    def _decision_signature(payload: Dict[str, Any]) -> str:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    async def _publish_plan_handoff(
        self,
        *,
        task_instruction: str,
        signature: str,
    ) -> None:
        """Let Gate push the current Planner task to this branch's Worker."""
        shared = self.shared_lessons
        if shared is None:
            return
        compact_task = " ".join(str(task_instruction or "").split())
        content = f"plan r{self.plan_state.revision}: {compact_task}"[:100]
        if not compact_task:
            return
        key = f"plan-handoff:{self.branch_id}"
        try:
            if hasattr(shared, "publish"):
                await shared.publish(
                    producer_role="planner",
                    message_kind="plan_handoff",
                    content=content,
                    type="TRIED",
                    audience=("worker", "implementer"),
                    visibility="branch",
                    priority=3,
                    thread_id=self.thread_id,
                    key=key,
                    version=self.plan_state.revision,
                )
            elif hasattr(shared, "propose"):
                await shared.propose(
                    thread_id=self.thread_id,
                    type="TRIED",
                    content=content,
                    branch_id=self.branch_id,
                    producer_role="planner",
                    message_kind="plan_handoff",
                    audience=("worker", "implementer"),
                    visibility="branch",
                    priority=3,
                    key=key,
                    version=self.plan_state.revision,
                )
        except Exception as exc:
            logger.warning(f"[PlannerAgent] Gate plan handoff failed: {exc}")

    def _record_rejection(self, action_name: str, message: str) -> None:
        self.task_entries.append({
            "attempt": self.attempt,
            "status": "rejected",
            "rejected_action": action_name,
            "mode": self.mode_name or "unknown",
            "corrective_message": message,
        })

    def _repair_blocked_submit(
        self,
        decision: Dict[str, Any],
        *,
        category: str,
        blocking_evidence_ids: tuple[str, ...] = (),
    ) -> Optional[Dict[str, Any]]:
        """Turn a recoverable submit gate into concrete Worker execution.

        A submit rejection should not consume a Planner attempt without changing
        repository evidence. When a delegate surface and branch budget are still
        available, deterministically route the same attempt to the smallest
        corrective implementation/verification task.
        """
        delegate_tool = next(
            (tool for tool in self.tools if tool.name == "delegate_task"), None
        )
        if delegate_tool is None or (
            self.allowed_actions is not None
            and "delegate_task" not in self.allowed_actions
        ):
            return None

        original_plan = dict(decision.get("plan") or {})
        original_objective = str(
            original_plan.get("objective") or self.instruction or "complete deliverable"
        )
        evidence_ids = tuple(dict.fromkeys(str(item) for item in blocking_evidence_ids))

        if category == "unresolved_validation_failure":
            evidence_text = ", ".join(evidence_ids[:8]) or "current Gate failures"
            objective = "Resolve current-revision validation failures before submission"
            task_instruction = (
                "CORRECTIVE VALIDATION RECOVERY. Do not submit or only report findings. "
                "Inspect the blocked current-revision evidence, reproduce its exact "
                "command/path scope, then either fix the deliverable or run a later "
                "successful check that covers the same failed scope. Preserve the task "
                "contract and finish with structured evidence mapping each remaining "
                "requirement to an actually run check. "
                f"Blocked evidence: {evidence_text}. Original objective: {original_objective}"
            )
            expected_evidence = [
                "current-revision successful verification covering each blocked failure scope"
            ]
            success_criteria = [
                "no current-revision validation failure remains unresolved",
                "the requested behavior remains covered by executed evidence",
            ]
        elif category == "coverage_incomplete":
            objective = "Complete requirement-level behavioral coverage before submission"
            missing = ", ".join(self.plan_state.missing_requirement_ids) or "unmapped requirements"
            task_instruction = (
                "CORRECTIVE COVERAGE PASS. Preserve the current source patch. Review the "
                "delegated acceptance checklist and structured execution evidence, then "
                "implement any genuinely missing behavior. Run current-revision behavioral "
                "checks for every missing requirement ID and one relevant boundary or "
                "adjacent regression case. Do not treat a generic green build or unrelated "
                "test as requirement coverage. Finish only with PATCH_SUMMARY fields "
                "covered=R1,... | remaining=none | evidence=R1:<actual command/result>; ... "
                f"Missing or unmapped IDs: {missing}. Original objective: {original_objective}"
            )
            expected_evidence = [
                "current-revision command/result mapped to every acceptance requirement ID",
                "one relevant boundary or adjacent regression result",
            ]
            success_criteria = [
                "every acceptance requirement ID has behavioral execution evidence",
                "no requirement remains and no current-revision check is failing",
            ]
        else:
            objective = "Establish current-revision evidence for the deliverable"
            task_instruction = (
                "CORRECTIVE VERIFICATION. The repository has a deliverable patch but no "
                "accepted verification for its current revision. Do not submit or only "
                "report findings. Translate the requested outcome into observable "
                "requirements, run the narrowest behavioral reproduction covering each "
                "requirement plus one relevant boundary/regression check, fix source if a "
                "check fails, and finish with exact commands and results. "
                f"Original objective: {original_objective}"
            )
            expected_evidence = [
                "current-revision behavioral verification mapped to every task requirement",
                "one relevant boundary or adjacent regression result",
            ]
            success_criteria = [
                "all requested behaviors have executed current-revision evidence",
                "the focused boundary or regression check passes",
            ]

        repaired = dict(decision)
        repaired["action"] = "delegate_task"
        repaired["reasoning"] = (
            f"Submit was recoverably blocked by {category}; executing corrective work."
        )
        repaired["plan"] = {
            "objective": objective,
            "assumptions": [],
            "expected_evidence": expected_evidence,
            "success_criteria": success_criteria,
            "read_only": False,
        }
        repaired["params"] = {
            "task_instruction": task_instruction[:2600],
            "context": (
                f"repaired_from=submit; category={category}; "
                f"blocking_evidence={','.join(evidence_ids[:8])}"
            )[:1200],
            "read_only": False,
        }
        return repaired

    def _repair_unsupported_plan_for_execution(
        self,
        decision: Dict[str, Any],
        proposal: PlanProposal,
        verdict: Any,
        available_evidence_ids: set[str],
    ) -> Optional[Dict[str, Any]]:
        """Make uncertain implementation premises conditional instead of stalling."""

        if (
            decision.get("action") != "delegate_task"
            or not getattr(verdict, "missing_evidence", ())
            or "previously invalidated" in str(getattr(verdict, "reason", ""))
        ):
            return None

        unsupported_claims = []
        for assumption in proposal.assumptions:
            if not assumption.critical:
                continue
            if set(assumption.evidence_ids).intersection(available_evidence_ids):
                continue
            unsupported_claims.append(assumption.claim)
        if not unsupported_claims:
            unsupported_claims = [
                str(item) for item in getattr(verdict, "missing_evidence", ()) if str(item)
            ]
        unsupported_claims = list(dict.fromkeys(unsupported_claims))[:6]
        if not unsupported_claims:
            return None

        compact_claims = [" ".join(claim.split())[:300] for claim in unsupported_claims]
        task_lines = "\n".join(f"- {claim}" for claim in compact_claims)
        original_params = dict(decision.get("params") or {})
        if proposal.is_probe or proposal.read_only:
            repaired = dict(decision)
            repaired["reasoning"] = "Malformed explicit probe was bounded and repaired."
            repaired["plan"] = {
                "objective": f"Verify premises: {proposal.objective}"[:500],
                "assumptions": [
                    {"claim": claim, "evidence_ids": [], "probe": True}
                    for claim in compact_claims
                ],
                "expected_evidence": list(proposal.expected_evidence),
                "success_criteria": list(proposal.success_criteria),
                "read_only": True,
                "probe_scope": list(proposal.probe_scope)[:6] or compact_claims,
            }
            repaired["params"] = {
                "task_instruction": (
                    "READ-ONLY PROBE. Do not edit files. Confirm or reject these "
                    f"premises with exact repository evidence:\n{task_lines}"
                )[:1800],
                "context": str(original_params.get("context") or ""),
                "read_only": True,
                "max_steps": int(self.probe_max_steps),
            }
            return repaired

        supported_assumptions = [
            {
                "claim": assumption.claim,
                "evidence_ids": list(assumption.evidence_ids),
                "probe": False,
            }
            for assumption in proposal.assumptions
            if set(assumption.evidence_ids).intersection(available_evidence_ids)
        ]
        original_task = str(original_params.get("task_instruction") or proposal.objective)
        repaired = dict(decision)
        repaired["reasoning"] = (
            "Unsupported premises were converted to verify-first implementation work."
        )
        repaired["plan"] = {
            "objective": proposal.objective[:500],
            "assumptions": supported_assumptions,
            "expected_evidence": list(proposal.expected_evidence),
            "success_criteria": list(proposal.success_criteria),
            "read_only": False,
        }
        repaired["params"] = {
            "task_instruction": (
                "VERIFY-FIRST IMPLEMENTATION. Briefly inspect the uncertain premises below, "
                "then continue in this same delegation: follow repository evidence to the "
                "correct source, implement the smallest sound fix, and run focused checks. "
                "Do not spend the delegation only reporting findings.\n"
                f"Uncertain premises:\n{task_lines}\nOriginal task:\n{original_task}"
            )[:2400],
            "context": str(original_params.get("context") or ""),
            "read_only": False,
        }
        return repaired


    def _format_subtask_history(self) -> str:
        """Render a bounded decision history; Gate carries detailed evidence."""
        if not self.task_entries:
            return "No subtasks completed yet."

        def compact(value: Any, limit: int) -> str:
            text = " ".join(str(value or "").split())
            if len(text) <= limit:
                return text
            return text[: max(0, limit - 18)].rstrip() + " ...[truncated]"

        lines = []
        done_count = 0
        all_issues = []
        retained_entries = self.task_entries[-5:]
        omitted = len(self.task_entries) - len(retained_entries)
        if omitted:
            lines.append(f"[{omitted} earlier attempt(s) omitted; use adaptive state and Gate evidence]")

        for e in retained_entries:
            if e.get("status") == "rejected":
                entry_lines = [
                    f'[Attempt {e["attempt"]}] ❌ rejected | '
                    f'action={e.get("rejected_action", "?")!r} | mode={e.get("mode", "?")}',
                    f'└─ {compact(e.get("corrective_message", "Action rejected (no further detail)."), 800)}',
                ]
                lines.append("\n".join(entry_lines))
                continue

            emoji = "✅" if e["status"] == "done" else "⚠️"
            steps_info = f'{e.get("steps_taken", "?")}/{e.get("max_steps", 30)}'
            model_display = e.get("model", "?")

            entry_lines = [
                f'[Attempt {e["attempt"]}] {emoji} {e["status"]} | Model: {model_display} | Steps: {steps_info}',
                f'├─ Task: {compact(e.get("instruction", "N/A"), 1200)}',
            ]

            if e.get("message"):
                entry_lines.append(f'├─ Message: {compact(e["message"], 1600)}')
            evidence = e.get("execution_evidence") or {}
            if evidence:
                files = ", ".join((evidence.get("changed_files") or [])[:8]) or "none"
                entry_lines.append(
                    f'├─ Patch: {evidence.get("patch_state", "unknown")} | files={files}'
                )
                tests = evidence.get("tests") or []
                if tests:
                    rendered_tests = [
                        f'{test.get("status", "unknown")}:{compact(test.get("command"), 100)}'
                        for test in tests[-4:]
                        if isinstance(test, dict)
                    ]
                    entry_lines.append(f'├─ Tests: {rendered_tests}')
                remaining = evidence.get("requirements_remaining") or []
                if remaining:
                    entry_lines.append(f'├─ Remaining requirements: {remaining[:6]}')
                if evidence.get("blocker"):
                    entry_lines.append(
                        f'├─ Blocker: {compact(evidence.get("blocker"), 500)}'
                    )
                if evidence.get("recommended_next_action"):
                    entry_lines.append(
                        f'├─ Recommended next: '
                        f'{compact(evidence.get("recommended_next_action"), 500)}'
                    )
            issues = e.get("issues", [])
            if isinstance(issues, str):
                issues = [issues]
            if issues:
                compact_issues = [compact(issue, 400) for issue in issues[:5]]
                entry_lines.append(f'├─ ❌ Issues: {compact_issues}')
                all_issues.extend(compact_issues)

            entry_lines[-1] = entry_lines[-1].replace('├─', '└─')

            lines.append("\n".join(entry_lines))

            if e["status"] == "done":
                done_count += 1

        # Summary
        summary_lines = ["---", f"Recent summary: {done_count}/{len(retained_entries)} retained subtasks done"]
        if all_issues:
            summary_lines.append(f"❌ All issues: {all_issues}")

        lines.append("\n".join(summary_lines))

        return "\n\n".join(lines)

    async def step(self, observation, history, **kwargs) -> tuple:
        """Execute one orchestration decision."""
        self.attempt += 1
        logger.info(f"[PlannerAgent] Step {self.attempt}/{self.max_attempts}")

        subtask_history = self._format_subtask_history()
        logger.info(f"[PlannerAgent] Subtask history:\n{subtask_history}")

        shared_lessons_block = ""
        if self.shared_lessons is not None:
            try:
                if hasattr(self.shared_lessons, "render_for"):
                    shared_lessons_block = await self.shared_lessons.render_for(
                        role="planner",
                        thread_id=self.thread_id,
                        branch_id=self.branch_id,
                        current_task=self.instruction,
                        window_tokens=self.shared_lessons_window_tokens,
                        phase="review",
                        recipient_id=f"planner:t{self.thread_id}",
                        delivery_mode=(
                            "delta" if self._control_mode() == "enforce" else "snapshot"
                        ),
                    )
                elif self.shared_lessons_render_mode == "patch_selective_unfold":
                    shared_lessons_block = await self.shared_lessons.render_patch_selective_unfold()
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
                        "patch_digest_local_only",
                        "patch_clean_local_only",
                        "patch_clean_delayed_local",
                    ):
                        shared_lessons_block = ""
                    else:
                        shared_lessons_block = await self.shared_lessons.render_peer_digest(
                            window_tokens=self.shared_lessons_window_tokens,
                            viewer_thread_id=self.thread_id,
                            allowed_types=(
                                ("PATCH_SUMMARY",)
                                if self.shared_lessons_render_mode in (
                                    "patch_digest",
                                    "patch_fail_digest",
                                    "patch_evidence_digest",
                                )
                                else None
                            ),
                        )
                else:
                    shared_lessons_block = await self.shared_lessons.render(
                        window_tokens=self.shared_lessons_window_tokens)
            except Exception as e:
                logger.warning(f"[PlannerAgent] shared_lessons render failed: {e}")

        control_block = ""
        if self.shared_lessons is not None and hasattr(
            self.shared_lessons, "render_control_directive"
        ):
            try:
                control_block = str(
                    self.shared_lessons.render_control_directive(
                        branch_id=self.branch_id
                    ) or ""
                ).strip()
            except Exception as exc:
                logger.warning(
                    f"[PlannerAgent] Gate directive render failed: {exc}"
                )
        if control_block:
            shared_lessons_block = (
                f"{control_block}\n\n{shared_lessons_block}".strip()
            )

        diversify_prefix = ""
        if self.n_threads > 1 or self.branch_manager is not None:
            try:
                if self.branch_manager is not None:
                    diversify_prefix = self.branch_manager.policy_for(self.thread_id).prompt
                else:
                    from src.prompts.swebench_global import diversify_prompt
                    diversify_prefix = diversify_prompt(self.thread_id)
            except Exception:
                diversify_prefix = ""

        if self.prompt_builder:
            prompt = self.prompt_builder.build_prompt(
                instruction=self.instruction,
                meta=self.meta,
                attempt_index=self.attempt,
                max_attempts=self.max_attempts,
                subtask_history=subtask_history,
                thread_id=self.thread_id,
                n_threads=self.n_threads,
                shared_lessons_block=shared_lessons_block,
                diversify_prefix=diversify_prefix,
                adaptive_plan_state=self.plan_state.render(),
                cache_static_prefix_layout=self.prompt_cache_enabled,
                cache_static_prefix_min_chars=self.prompt_cache_min_prefix_chars,
            )
        else:
            prompt = (
                f"Task: {self.instruction}\n\n"
                f"Adaptive plan state:\n{self.plan_state.render()}\n\n"
                "Return JSON: "
                     "{{\"action\": \"...\", \"reasoning\": \"...\", \"params\": {{...}}}}"
            )

        # Log prompt
        logger.log_payload(
            LogLevel.INFO,
            f"PlannerAgent Attempt {self.attempt} Prompt",
            prompt,
        )
        logger.info(
            f"[PlannerAgent] prompt ready: attempt={self.attempt} chars={len(prompt)}"
        )

        # Get LLM decision
        logger.info(f"[PlannerAgent] Calling LLM...")
        resp = None
        timeout_retries = max(0, int(self.step_timeout_retries))
        for timeout_attempt in range(timeout_retries + 1):
            effective_timeout = constrain_task_llm_timeout(self.step_timeout)
            try:
                if effective_timeout is not None:
                    resp = await asyncio.wait_for(
                        self.llm(prompt, max_tokens=self.planner_max_tokens),
                        timeout=effective_timeout,
                    )
                else:
                    resp = await self.llm(
                        prompt,
                        max_tokens=self.planner_max_tokens,
                    )
                break
            except asyncio.TimeoutError as timeout_error:
                self.timeout_error_count += 1
                configured_timeout = (
                    None
                    if self.step_timeout is None or float(self.step_timeout) <= 0
                    else float(self.step_timeout)
                )
                deadline_limited = bool(
                    configured_timeout is not None
                    and effective_timeout is not None
                    and effective_timeout + 0.001 < configured_timeout
                )
                can_retry = (
                    timeout_attempt < timeout_retries
                    and not deadline_limited
                )
                timeout_info = {
                    "error": "planner_step_timeout",
                    "timeout_s": effective_timeout,
                    "attempt": timeout_attempt + 1,
                    "max_attempts": timeout_retries + 1,
                    "retrying": can_retry,
                    "planner_attempt": self.attempt,
                }
                if can_retry:
                    logger.warning(
                        "[PlannerAgent] LLM call timed out; preserving the same "
                        f"Planner attempt and prompt, then retrying: {timeout_info}"
                    )
                    continue
                logger.error(
                    "[PlannerAgent] LLM timeout retries exhausted: "
                    f"{timeout_info}"
                )
                raise PlannerStepTimeoutExhausted(
                    "Planner LLM timeout retries exhausted at logical attempt "
                    f"{self.attempt}"
                ) from timeout_error

        if resp is None:
            raise PlannerStepTimeoutExhausted(
                f"Planner LLM returned no response at logical attempt {self.attempt}"
            )

        # Log response
        logger.log_payload(
            LogLevel.INFO,
            f"PlannerAgent Attempt {self.attempt} Raw Response",
            resp,
        )
        logger.info(
            f"[PlannerAgent] response received: attempt={self.attempt} chars={len(resp)}"
        )

        parser = self.decision_parser or parse_json_response
        decision = parser(resp)

        # Log parsed decision
        decision_msg = f"\n{'='*80}\n[PlannerAgent Attempt {self.attempt}] PARSED DECISION:\n{'='*80}\n{json.dumps(decision, indent=2, ensure_ascii=False)}\n{'='*80}\n"
        logger.log_to_file(LogLevel.INFO, decision_msg)
        logger.info(
            f"[PlannerAgent] decision parsed: action={decision.get('action')!r}"
        )

        action_name = decision.get("action")
        params = decision.get("params", {})

        if action_name == "submit" and self._control_mode() != "enforce":
            submit_tool = next((tool for tool in self.tools if tool.name == "submit"), None)
            submit_env = getattr(submit_tool, "env", None)
            patch = (
                await inspect_repo_patch(submit_env)
                if submit_env is not None
                else {"patch_state": "unknown"}
            )
            error, detail = ("", "")
            if submit_env is not None:
                error, detail = submission_block_reason(
                    patch,
                    require_nonempty=bool(
                        getattr(submit_tool, "require_source_patch", True)
                    ),
                    require_valid=bool(
                        getattr(submit_tool, "require_valid_patch", True)
                    ),
                )
            if error:
                message = (
                    f"{error}: submission is blocked by repository readiness checks: "
                    f"{detail}. Delegate a patch-producing or cleanup task, then verify it."
                )
                self._record_rejection(action_name, message)
                if error == "empty_source_patch":
                    self.plan_state.enter_implementation_phase(
                        patch_required=True,
                        remaining_steps=int(
                            getattr(submit_env, "_solver_branch_steps_remaining", 0)
                            or 0
                        ),
                    )
                else:
                    self.plan_state.reject(reason=message)
                return {
                    "action": "error",
                    "error": message,
                    "plan_category": error,
                    "execution_evidence": patch,
                }, resp

        if action_name == "delegate_task" and self.plan_state.phase in {
            "implementation",
            "emergency_patch",
        }:
            params = dict(params)
            instruction = str(params.get("task_instruction") or "")
            phase_rule = (
                "Produce the smallest sound non-test source patch"
                if self.plan_state.patch_state == "none"
                else "Work only on completing, testing, or correcting the current source patch"
            )
            params["task_instruction"] = (
                "PROTECTED IMPLEMENTATION PHASE. Do not spend this delegation on broad "
                f"exploration or a read-only report. {phase_rule}, then run the narrowest "
                "relevant check. "
                f"Current task: {instruction}"
            )[:2600]
            params["read_only"] = False
            decision["params"] = params
            if isinstance(decision.get("plan"), dict):
                decision["plan"] = dict(decision["plan"])
                decision["plan"]["read_only"] = False

        if self.allowed_actions is not None and action_name not in self.allowed_actions:
            mode_tag = self.mode_name or "unknown"
            allowed_list = list(self.allowed_actions)
            err = (
                f"action {action_name!r} not allowed in mode={mode_tag}; "
                f"allowed actions: {allowed_list}"
            )
            logger.warning(
                f"[PlannerAgent] mode={mode_tag} action={action_name!r} REJECTED ({err})"
            )
            self.task_entries.append({
                "attempt": self.attempt,
                "status": "rejected",
                "rejected_action": action_name,
                "mode": mode_tag,
                "allowed_actions": allowed_list,
                "corrective_message": (
                    f"Action '{action_name}' is not a PlannerAgent action. "
                    f"Allowed in mode={mode_tag}: {', '.join(allowed_list)}. "
                    "Do NOT emit local ImplementerAgent commands here (bash, open, "
                    "str_replace, create, goto, scroll_*, edit, find_file, "
                    "search_*) — those are executed by the ImplementerAgent via "
                    "delegate_task, not by PlannerAgent."
                ),
            })
            return {"action": "error", "error": err, "mode": mode_tag,
                    "rejected_action": action_name}, resp

        proposal = None
        branch_node = None
        task_id = None
        available_before = self._available_evidence_ids()
        verification_before = self._verification_ids()

        semantic_submit_judgment = None
        semantic_submit_approved = False
        if action_name == "submit":
            try:
                semantic_submit_judgment = (
                    await self._review_submit_with_semantic_gate()
                )
            except Exception as exc:
                logger.warning(
                    "[PlannerAgent] semantic submit Gate failed closed: "
                    f"{exc}"
                )
            if semantic_submit_judgment is not None:
                decision["gate_submit_judgment"] = (
                    semantic_submit_judgment.to_dict()
                )
                semantic_submit_approved = (
                    str(semantic_submit_judgment.decision).upper() == "SUBMIT"
                )
                logger.info(
                    "[PlannerAgent] semantic submit Gate judgment: "
                    f"{semantic_submit_judgment.decision}: "
                    f"{semantic_submit_judgment.reason}"
                )

        if (
            action_name == "submit"
            and not semantic_submit_approved
            and self._control_mode() != "enforce"
        ):
            coverage_required = bool(
                self.require_current_revision_verification
                and self.plan_state.worker_status not in {"not_run", "submitted"}
                and not self.plan_state.coverage_complete
            )
            if coverage_required:
                missing = ", ".join(self.plan_state.missing_requirement_ids) or "unmapped requirements"
                message = (
                    "coverage_incomplete: current-revision checks are not mapped to every "
                    f"acceptance requirement ({missing})"
                )
                repaired = self._repair_blocked_submit(
                    decision,
                    category="coverage_incomplete",
                )
                if repaired is not None:
                    logger.info(
                        "[PlannerAgent] repaired incomplete-coverage submit to corrective work"
                    )
                    decision = repaired
                    action_name = decision["action"]
                    params = decision["params"]
                else:
                    self._record_rejection(action_name, message)
                    self.plan_state.reject(reason=message)
                    return {
                        "action": "error",
                        "error": message,
                        "plan_category": "coverage_incomplete",
                        "missing_requirement_ids": list(
                            self.plan_state.missing_requirement_ids
                        ),
                    }, resp

        if (
            action_name == "submit"
            and not semantic_submit_approved
            and self._control_mode() != "enforce"
        ):
            blocking_failures = self._unresolved_validation_failure_ids()
            if blocking_failures:
                message = (
                    "unresolved_validation_failure: Gate observed a local test, build, "
                    "static-check, or reproduction failure at the current repository "
                    "revision. Revise the deliverable or run a later successful check "
                    "covering the failed scope."
                )
                repaired = self._repair_blocked_submit(
                    decision,
                    category="unresolved_validation_failure",
                    blocking_evidence_ids=blocking_failures,
                )
                if repaired is not None:
                    logger.info(
                        "[PlannerAgent] repaired blocked submit to corrective validation"
                    )
                    decision = repaired
                    action_name = decision["action"]
                    params = decision["params"]
                else:
                    plan_payload = self._plan_payload(decision)
                    dynamic_signature = self._decision_signature(plan_payload)
                    self._record_rejection(action_name, message)
                    self.plan_state.begin(
                        plan=plan_payload,
                        task_instruction=str(params.get("task_instruction", "")),
                        signature=dynamic_signature,
                    )
                    self.plan_state.reject(
                        reason=message,
                        evidence_ids=blocking_failures,
                    )
                    return {
                        "action": "error",
                        "error": message,
                        "plan_signature": dynamic_signature,
                        "plan_category": "unresolved_validation_failure",
                        "blocking_evidence_ids": list(blocking_failures),
                    }, resp
            if (
                action_name == "submit"
                and self.require_current_revision_verification
                and not verification_before
            ):
                message = (
                    "current_revision_verification_required: run a focused test, build, "
                    "static check, or explicit reproduction against the current patch "
                    "before submission"
                )
                repaired = self._repair_blocked_submit(
                    decision,
                    category="current_revision_verification_required",
                )
                if repaired is not None:
                    logger.info(
                        "[PlannerAgent] repaired blocked submit to corrective verification"
                    )
                    decision = repaired
                    action_name = decision["action"]
                    params = decision["params"]
                else:
                    plan_payload = self._plan_payload(decision)
                    dynamic_signature = self._decision_signature(plan_payload)
                    self._record_rejection(action_name, message)
                    self.plan_state.begin(
                        plan=plan_payload,
                        task_instruction=str(params.get("task_instruction", "")),
                        signature=dynamic_signature,
                    )
                    self.plan_state.reject(reason=message)
                    return {
                        "action": "error",
                        "error": message,
                        "plan_signature": dynamic_signature,
                        "plan_category": "current_revision_verification_required",
                    }, resp

        plan_payload = self._plan_payload(decision)
        dynamic_signature = self._decision_signature(plan_payload)
        gate_preflight = None
        if self.shared_lessons is not None and hasattr(
            self.shared_lessons, "preflight_action"
        ):
            patch_for_gate = {}
            if action_name == "submit":
                submit_tool = next(
                    (tool for tool in self.tools if tool.name == "submit"), None
                )
                submit_env = getattr(submit_tool, "env", None)
                if submit_env is not None:
                    patch_for_gate = await inspect_repo_patch(submit_env)
            gate_preflight = await self.shared_lessons.preflight_action(
                branch_id=self.branch_id,
                action=str(action_name or ""),
                params=params,
                plan=plan_payload,
                repo_revision=(
                    patch_for_gate.get("repo_revision")
                    or patch_for_gate.get("artifact_fingerprint")
                    or None
                ),
                artifact_fingerprint=patch_for_gate.get("artifact_fingerprint"),
                evidence_ids=(
                    self._verification_ids(
                        repo_revision=(
                            patch_for_gate.get("repo_revision")
                            or patch_for_gate.get("artifact_fingerprint")
                            or None
                        ),
                        artifact_fingerprint=patch_for_gate.get(
                            "artifact_fingerprint"
                        ),
                        require_scoped=True,
                    )
                    if action_name == "submit" else available_before
                ),
                validation_failure_ids=(
                    self._unresolved_validation_failure_ids(
                        repo_revision=(
                            patch_for_gate.get("repo_revision")
                            or patch_for_gate.get("artifact_fingerprint")
                            or None
                        )
                    )
                    if action_name == "submit" else ()
                ),
                requirements_remaining=(
                    self.plan_state.requirements_remaining
                    if action_name == "submit" else ()
                ),
                patch_state=str(patch_for_gate.get("patch_state") or "unknown"),
                patch_valid=bool(patch_for_gate.get("patch_valid", True)),
                budget_remaining=int(
                    getattr(
                        getattr(
                            next(
                                (
                                    tool for tool in self.tools
                                    if tool.name == "delegate_task"
                                ),
                                None,
                            ),
                            "env",
                            None,
                        ),
                        "_solver_branch_steps_remaining",
                        0,
                    )
                    or 0
                ),
            )
            decision["gate_directive"] = gate_preflight.to_dict()
            blocking_actions = {
                DirectiveAction.REUSE_EVIDENCE,
                DirectiveAction.REQUEST_NOVELTY,
                DirectiveAction.AVOID_DUPLICATE,
                DirectiveAction.REVISE,
                DirectiveAction.VERIFY,
                DirectiveAction.CONVERGE,
            }
            if (
                gate_preflight.enforced
                and gate_preflight.action in blocking_actions
                and not (
                    action_name == "submit" and semantic_submit_approved
                )
            ):
                message = (
                    "gate_control_blocked: "
                    + ", ".join(gate_preflight.reason_codes)
                )
                self._record_rejection(str(action_name), message)
                self.plan_state.reject(
                    reason=message,
                    evidence_ids=(
                        gate_preflight.blocking_evidence_ids
                        or gate_preflight.reusable_evidence_ids
                    ),
                )
                return {
                    "action": "error",
                    "error": message,
                    "plan_category": gate_preflight.action.value,
                    "gate_directive": gate_preflight.to_dict(),
                }, resp
            if action_name == "delegate_task":
                # This is framework metadata, not part of the model-visible
                # tool schema. It lets DelegateTaskTool reduce each Worker
                # result against the exact intent authorized by Gate.
                params = dict(params)
                params["_gate_directive"] = gate_preflight.to_dict()
                decision["params"] = params
        if self.plan_regulator is not None:
            proposal = PlanProposal.from_decision(
                plan_payload,
                branch_id=self.branch_id,
                context_version=self._context_version(available_before),
            )
            dynamic_signature = proposal.signature

        if self.plan_state.rejects_unchanged(dynamic_signature):
            message = (
                "dynamic_replan_required: the previous Worker outcome was incomplete or "
                "invalid; revise the plan or task instead of replaying it unchanged"
            )
            self._record_rejection(action_name, message)
            self.plan_state.reject_replay(reason=message)
            return {
                "action": "error",
                "error": message,
                "plan_signature": dynamic_signature,
                "plan_category": "dynamic_replan_required",
            }, resp

        if (
            self.plan_regulator is not None
            and not (action_name == "submit" and semantic_submit_approved)
        ):
            verdict = self.plan_regulator.review(
                proposal,
                available_before,
                evidence_metadata=self._evidence_metadata(),
            )
            if not verdict.approved:
                repaired_decision = self._repair_unsupported_plan_for_execution(
                    decision,
                    proposal,
                    verdict,
                    available_before,
                )
                if repaired_decision is not None:
                    logger.info(
                        "[PlannerAgent] repaired unsupported plan to verify-first implementation"
                    )
                    decision = repaired_decision
                    action_name = decision["action"]
                    params = decision["params"]
                    plan_payload = self._plan_payload(decision)
                    proposal = PlanProposal.from_decision(
                        plan_payload,
                        branch_id=self.branch_id,
                        context_version=self._context_version(available_before),
                    )
                    dynamic_signature = proposal.signature
                    verdict = self.plan_regulator.review(
                        proposal,
                        available_before,
                        evidence_metadata=self._evidence_metadata(),
                    )
            if not verdict.approved:
                message = f"{verdict.category.value}: {verdict.reason}"
                self._record_rejection(action_name, message)
                self.plan_state.begin(
                    plan=plan_payload,
                    task_instruction=str(params.get("task_instruction", "")),
                    signature=dynamic_signature,
                )
                self.plan_state.reject(reason=message, evidence_ids=available_before)
                if self.branch_manager is not None:
                    branch_node = self.branch_manager.expand(
                        self.thread_id,
                        plan=self._plan_payload(decision),
                        context={"plan_verdict": message},
                    )
                    self.branch_manager.prune(branch_node.branch_id, reason=message)
                ledger = getattr(self.shared_lessons, "task_ledger", None)
                if ledger is not None:
                    # The ledger object is shared so both branches remain
                    # observable, but execution leases must be branch-local.
                    # Otherwise identical proposals in pass@2 contend for the
                    # same lease and one first-class solver can be blocked.
                    task_id = f"plan:{self.branch_id}:{proposal.signature[:16]}"
                    ledger.ensure(task_id, proposal.objective or str(action_name), branch_id=self.branch_id)
                    ledger.transition(task_id, "INVALIDATED", reason=message, force=True)
                return {
                    "action": "error",
                    "error": message,
                    "plan_signature": proposal.signature,
                    "plan_category": verdict.category.value,
                }, resp

            if action_name == "delegate_task" and proposal.read_only:
                params = dict(params)
                params["read_only"] = True
                if not params.get("max_steps"):
                    params["max_steps"] = int(self.probe_max_steps)
                decision["params"] = params

            if self.branch_manager is not None:
                branch_node = self.branch_manager.expand(
                    self.thread_id,
                    plan=self._plan_payload(decision),
                    context={"plan_signature": proposal.signature},
                )
                self.branch_manager.promote(branch_node.branch_id)

            ledger = getattr(self.shared_lessons, "task_ledger", None)
            if ledger is not None:
                task_id = f"plan:{self.branch_id}:{proposal.signature[:16]}"
                task = ledger.ensure(
                    task_id,
                    proposal.objective or str(action_name),
                    branch_id=self.branch_id,
                )
                if task.state.value == "INVALIDATED":
                    ledger.transition(task_id, "OPEN", reason="new evidence permits review")
                if task.state.value == "DONE":
                    # A repeated submit/convergence decision may reuse an
                    # already validated plan. DONE is terminal and must not be
                    # claimed again.
                    task_id = None
                else:
                    ledger.claim(task_id, self.branch_id)
                    ledger.transition(task_id, "RUNNING", owner=self.branch_id)

        if action_name == "delegate_task" and not bool(params.get("read_only")):
            params = dict(params)
            params["task_instruction"] = _with_acceptance_checklist(
                str(params.get("task_instruction") or ""),
                plan_payload,
            )
            decision["params"] = params

        self.plan_state.begin(
            plan=plan_payload,
            task_instruction=str(params.get("task_instruction", "")),
            signature=dynamic_signature,
        )
        if action_name == "delegate_task":
            await self._publish_plan_handoff(
                task_instruction=str(params.get("task_instruction", "")),
                signature=dynamic_signature,
            )

        # Execute tool
        tool = next((t for t in self.tools if t.name == action_name), None)
        if not tool:
            return {"action": "error", "error": f"Unknown action: {action_name}"}, resp

        if action_name == "submit" and semantic_submit_approved:
            # Arm the one-shot bypass only when submission is about to execute.
            # Earlier authorization could leak into a later attempt if another
            # control layer repaired or rejected this decision first.
            authorize = getattr(tool, "authorize_semantic_gate_once", None)
            if callable(authorize):
                authorize(semantic_submit_judgment)

        result = await tool(**params)
        if semantic_submit_judgment is not None and action_name == "submit":
            result["gate_submit_judgment"] = (
                semantic_submit_judgment.to_dict()
            )
            result.setdefault(
                "semantic_gate_approved",
                semantic_submit_approved,
            )

        control_already_reduced = bool(
            (result.get("execution_evidence") or {}).get(
                "gate_control_reduced"
            )
        )
        if (
            not control_already_reduced
            and self.shared_lessons is not None
            and hasattr(self.shared_lessons, "observe_control_result")
        ):
            try:
                next_directive = await self.shared_lessons.observe_control_result(
                    branch_id=self.branch_id,
                    action=str(action_name or ""),
                    params=params,
                    plan=plan_payload,
                    result=result,
                    directive=gate_preflight,
                    budget_remaining=int(
                        (result.get("execution_evidence") or {}).get(
                            "branch_steps_remaining", 0
                        )
                        or 0
                    ),
                )
                result["gate_directive"] = next_directive.to_dict()
            except Exception as exc:
                logger.warning(
                    f"[PlannerAgent] Gate result reduction failed without blocking: {exc}"
                )

        plan_verdict = None
        available_after = self._available_evidence_ids()
        dynamic_new_evidence = available_after.difference(available_before)
        verdict_reason = ""
        if proposal is not None:
            if action_name == "submit":
                # Official grades are terminal, branch-local evaluator output.
                # Give the regulator a local evidence-progress marker without
                # publishing the score into the cross-branch Gate.
                available_after.add(
                    f"submit:{self.branch_id}:{proposal.signature[:16]}"
                )
            new_verification = self._verification_ids().difference(verification_before)
            finish = result.get("finish_result") or {}
            execution_success = not bool(result.get("error"))
            execution_evidence = result.get("execution_evidence") or {}
            coverage_satisfied = bool(
                params.get("read_only")
                or execution_evidence.get("coverage_complete")
            )
            criteria_met = bool(
                result.get("success")
                if action_name == "submit"
                else str(finish.get("status", "")).lower() == "done"
                    and not (finish.get("issues") or [])
                    and bool(new_verification)
                    and coverage_satisfied
            )
            plan_verdict = self.plan_regulator.observe_result(
                proposal,
                {
                    "execution_success": execution_success,
                    "model_consistent": not bool(result.get("error")),
                    "success_criteria_met": criteria_met,
                },
                self._context_version(available_after),
                available_after,
            )
            message = f"{plan_verdict.category.value}: {plan_verdict.reason}"
            verdict_reason = message
            ledger = getattr(self.shared_lessons, "task_ledger", None)
            if ledger is not None and task_id is not None:
                task = ledger.get(task_id)
                if task.state.value == "DONE":
                    task_id = None
            if ledger is not None and task_id is not None:
                if plan_verdict.approved:
                    # A delegated implementation can legitimately outlive the
                    # task lease. Reclaim the expired task before validating
                    # instead of turning successful work into an invalid
                    # OPEN -> VALIDATING transition.
                    task = ledger.get(task_id)
                    if task.state.value == "OPEN":
                        ledger.claim(task_id, self.branch_id)
                        ledger.transition(task_id, "RUNNING", owner=self.branch_id)
                    ledger.transition(task_id, "VALIDATING", owner=self.branch_id)
                    ledger.transition(
                        task_id,
                        "DONE",
                        owner=self.branch_id,
                        evidence=plan_verdict.new_evidence_ids,
                    )
                elif plan_verdict.category == ErrorCategory.EXECUTION_ERROR:
                    ledger.transition(task_id, "BLOCKED", owner=self.branch_id, reason=message)
                else:
                    ledger.transition(task_id, "INVALIDATED", owner=self.branch_id, reason=message)
            if self.branch_manager is not None:
                self.branch_manager.observe(
                    self.thread_id,
                    {"plan_signature": proposal.signature, "verdict": message},
                )

        if action_name == "delegate_task":
            finish = result.get("finish_result") or {}
            fallback_approved = bool(
                not result.get("error")
                and str(finish.get("status", "")).lower() == "done"
                and not (finish.get("issues") or [])
                and dynamic_new_evidence
                and bool(
                    (result.get("execution_evidence") or {}).get(
                        "coverage_complete"
                    )
                )
            )
            self.plan_state.observe_worker(
                result=result,
                plan_approved=(
                    bool(plan_verdict.approved)
                    if plan_verdict is not None
                    else fallback_approved
                ),
                verdict_reason=verdict_reason,
                new_evidence_ids=(
                    plan_verdict.new_evidence_ids
                    if plan_verdict is not None
                    else dynamic_new_evidence
                ),
                evidence_after=available_after,
            )
        elif action_name == "submit":
            self.plan_state.observe_submit(
                success=bool(result.get("success")) and not bool(result.get("error")),
                outcome=(
                    str(result.get("error") or result.get("message") or "Official submission completed.")
                ),
                evidence_after=available_after,
            )

        self._update_task_entries(action_name, params, result)

        return {
            "action": action_name,
            "params": params,
            "result": result,
            "plan_signature": dynamic_signature,
            "plan_verdict": (
                plan_verdict.category.value if plan_verdict is not None else None
            ),
            "branch_node_id": getattr(branch_node, "branch_id", None),
            "plan_state": self.plan_state.render(),
            "subtask_history": subtask_history,
        }, resp

    def _update_task_entries(self, action: str, params: Dict, result: Dict) -> None:
        """Append a task_entries row after a tool call. The next attempt's
        prompt picks this up via `_format_subtask_history()`.

        renamed from `_update_context` (which used to maintain a
        `self.context` string that was passed to `build_prompt` as
        `prior_context` and never interpolated into the prompt template).
        Only the delegate-task path produces an entry; `submit` is
        terminal and has nothing to feed back to a next attempt.
        """
        if action != "delegate_task":
            return

        finish_result = result.get('finish_result') or {}
        if finish_result:
            entry_status = finish_result.get('status', 'partial')
            entry_message = finish_result.get('message', '')
            entry_issues = finish_result.get('issues', [])
        else:
            entry_status = 'partial'
            entry_message = 'ImplementerAgent did not finish (max steps reached).'
            entry_issues = ['ImplementerAgent timeout - did not call finish']

        self.task_entries.append({
            "attempt": self.attempt,
            "status": entry_status,
            "instruction": params.get('task_instruction', 'N/A'),
            "model": params.get('model', 'unknown'),
            "steps_taken": result.get('steps_taken', 0),
            "max_steps": result.get('statistics', {}).get('max_steps', 30),
            "cost": result.get('cost', 0),
            "message": entry_message,
            "issues": entry_issues,
            "execution_evidence": result.get("execution_evidence") or {},
        })

    async def run(self, request: Optional[str] = None) -> str:
        return "Orchestration via Runner"
