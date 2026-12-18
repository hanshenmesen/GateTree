"""Compact state carried between Planner decisions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Tuple


def _compact(value: Any, limit: int = 180) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _texts(values: Iterable[Any]) -> Tuple[str, ...]:
    compacted = (_compact(value, 120) for value in values)
    return tuple(dict.fromkeys(item for item in compacted if item))


@dataclass
class AdaptivePlanState:
    """Planner-owned summary of the last decision and its observed outcome.

    The state is intentionally small: Gate remains the evidence source of truth,
    while this object tells the next Planner turn whether to continue, revise, or
    submit and prevents a failed plan/task from being replayed unchanged.
    """

    revision: int = 0
    next_step: str = "PLAN"
    objective: str = ""
    task_instruction: str = ""
    last_signature: str = ""
    worker_status: str = "not_run"
    outcome: str = "No Worker result yet."
    unresolved_issues: Tuple[str, ...] = ()
    new_evidence_ids: Tuple[str, ...] = ()
    evidence_after: frozenset[str] = field(default_factory=frozenset)
    requires_replan: bool = False
    phase: str = "general"
    patch_state: str = "unknown"
    changed_files: Tuple[str, ...] = ()
    invalid_files: Tuple[str, ...] = ()
    test_summary: Tuple[str, ...] = ()
    validation_summary: Tuple[str, ...] = ()
    failure_type: str = ""
    requirement_ids: Tuple[str, ...] = ()
    covered_requirement_ids: Tuple[str, ...] = ()
    missing_requirement_ids: Tuple[str, ...] = ()
    coverage_complete: bool = False
    requirements_remaining: Tuple[str, ...] = ()
    blocker: str = ""
    recommended_next_action: str = ""

    def begin(
        self,
        *,
        plan: Mapping[str, Any],
        task_instruction: str,
        signature: str,
    ) -> None:
        self.revision += 1
        self.objective = _compact(plan.get("objective"), 180)
        self.task_instruction = _compact(task_instruction, 220)
        self.last_signature = str(signature or "")
        self.next_step = "EXECUTE"

    def reject(
        self,
        *,
        reason: str,
        evidence_ids: Iterable[str] = (),
    ) -> None:
        self.worker_status = "not_run"
        self.outcome = _compact(reason)
        self.unresolved_issues = (_compact(reason, 120),)
        self.new_evidence_ids = ()
        self.evidence_after = frozenset(str(item) for item in evidence_ids)
        self.requires_replan = True
        self.next_step = "REVISE"

    def reject_replay(self, *, reason: str) -> None:
        """Reject a stale repeat without discarding the prior Worker evidence."""
        self.outcome = _compact(reason)
        self.unresolved_issues = tuple(dict.fromkeys(
            (*self.unresolved_issues, _compact(reason, 120))
        ))
        self.requires_replan = True
        self.next_step = "REVISE"

    def observe_worker(
        self,
        *,
        result: Mapping[str, Any],
        plan_approved: bool,
        verdict_reason: str,
        new_evidence_ids: Iterable[str],
        evidence_after: Iterable[str],
    ) -> None:
        finish = result.get("finish_result") or {}
        status = str(finish.get("status") or "partial").strip().lower()
        issues = list(finish.get("issues") or [])
        if result.get("error"):
            issues.append(str(result["error"]))
        message = finish.get("message") or verdict_reason or "Worker returned without a completion message."
        execution = result.get("execution_evidence") or {}

        self.worker_status = status
        self.outcome = _compact(message)
        self.unresolved_issues = _texts(issues)
        self.new_evidence_ids = tuple(dict.fromkeys(str(item) for item in new_evidence_ids))
        self.evidence_after = frozenset(str(item) for item in evidence_after)
        self.patch_state = str(execution.get("patch_state") or "unknown")
        self.changed_files = _texts(execution.get("changed_files") or ())
        self.invalid_files = _texts(execution.get("invalid_files") or ())
        self.failure_type = _compact(execution.get("failure_type"), 80)
        self.requirement_ids = _texts(execution.get("requirement_ids") or ())
        self.covered_requirement_ids = _texts(
            execution.get("covered_requirement_ids") or ()
        )
        self.missing_requirement_ids = _texts(
            execution.get("missing_requirement_ids") or ()
        )
        self.coverage_complete = bool(execution.get("coverage_complete"))
        self.requirements_remaining = _texts(
            execution.get("requirements_remaining") or ()
        )
        self.blocker = _compact(execution.get("blocker"), 180)
        self.recommended_next_action = _compact(
            execution.get("recommended_next_action"), 180
        )
        tests = []
        for test in execution.get("tests") or ():
            if not isinstance(test, Mapping):
                continue
            tests.append(
                f"{test.get('status', 'unknown')}:{_compact(test.get('command'), 100)}"
            )
        self.test_summary = tuple(tests[-4:])
        validations = []
        for check in execution.get("checks") or execution.get("tests") or ():
            if not isinstance(check, Mapping):
                continue
            kind = str(check.get("kind") or "check")
            validations.append(
                f"{kind}:{check.get('status', 'unknown')}:"
                f"{_compact(check.get('command'), 100)}"
            )
        self.validation_summary = tuple(validations[-6:])
        self.requires_replan = not (
            plan_approved
            and status == "done"
            and not self.unresolved_issues
            and self.coverage_complete
        )
        self.next_step = "REVISE" if self.requires_replan else "SUBMIT_OR_EXTEND"

    def enter_implementation_phase(
        self,
        *,
        patch_required: bool,
        remaining_steps: int,
        emergency: bool = False,
    ) -> None:
        """Reserve the tail of the branch for patch production and verification."""
        self.phase = "emergency_patch" if emergency else "implementation"
        if patch_required:
            self.patch_state = "none"
            self.requires_replan = True
            self.next_step = "PATCH_REQUIRED"
            self.recommended_next_action = (
                "produce a non-test source patch before any submission"
            )
        elif self.next_step not in {"DONE", "SUBMIT_OR_EXTEND"}:
            self.next_step = "IMPLEMENT_OR_VERIFY"
        self.outcome = _compact(
            f"{self.phase} phase; {max(0, int(remaining_steps))} Worker steps remain"
        )

    def observe_submit(self, *, success: bool, outcome: str, evidence_after: Iterable[str]) -> None:
        self.worker_status = "submitted"
        self.outcome = _compact(outcome)
        self.unresolved_issues = () if success else (_compact(outcome, 120),)
        self.new_evidence_ids = ()
        self.evidence_after = frozenset(str(item) for item in evidence_after)
        self.requires_replan = not success
        self.next_step = "DONE" if success else "REVISE"

    def rejects_unchanged(self, signature: str) -> bool:
        """Require a revised semantic plan after an incomplete Worker result.

        Gate evidence may repair a premise, but it must still cause Planner to
        revise the plan/task instead of replaying the failed decision verbatim.
        """
        if not self.requires_replan or not self.last_signature:
            return False
        return str(signature) == self.last_signature

    def render(self) -> str:
        evidence = ", ".join(self.new_evidence_ids[:8]) or "none"
        issues = "; ".join(self.unresolved_issues[:4]) or "none"
        objective = self.objective or "not set"
        task = self.task_instruction or "not set"
        return (
            f"revision={self.revision} phase={self.phase} next={self.next_step} "
            f"worker={self.worker_status}\n"
            f"objective={objective}\n"
            f"last_task={task}\n"
            f"outcome={self.outcome} | unresolved={issues} | new_gate_evidence={evidence}\n"
            f"patch={self.patch_state} files={', '.join(self.changed_files[:8]) or 'none'} | "
            f"invalid_files={', '.join(self.invalid_files[:8]) or 'none'} | "
            f"failure_type={self.failure_type or 'none'}\n"
            f"checks={'; '.join(self.validation_summary) or 'none'}\n"
            f"coverage_complete={self.coverage_complete} | "
            f"requirements={','.join(self.requirement_ids) or 'unknown'} | "
            f"covered={','.join(self.covered_requirement_ids) or 'none'} | "
            f"missing={','.join(self.missing_requirement_ids) or 'unknown'}\n"
            f"requirements_remaining={'; '.join(self.requirements_remaining) or 'unknown'} | "
            f"blocker={self.blocker or 'none'} | next_action={self.recommended_next_action or 'unspecified'}"
        )
