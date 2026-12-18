"""Deterministic, domain-neutral execution control for :mod:`src.gate`.

The control plane deliberately reasons about generic execution primitives:
intent, scope, artifact identity, evidence, requirements, progress, and budget.
It does not know about a benchmark, programming language, repository layout, or
tool protocol. Semantic decisions stay with Planner/Worker; Gate only decides
which state transitions are currently safe and useful.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple


class GateControlMode(str, Enum):
    OFF = "off"
    SHADOW = "shadow"
    ENFORCE = "enforce"


class DirectivePhase(str, Enum):
    OBSERVE = "observe"
    ACT = "act"
    VERIFY = "verify"
    CONVERGE = "converge"
    SUBMIT = "submit"


class DirectiveAction(str, Enum):
    APPROVE = "approve"
    CONTINUE_WORKER = "continue_worker"
    REUSE_EVIDENCE = "reuse_evidence"
    REQUEST_NOVELTY = "request_novelty"
    AVOID_DUPLICATE = "avoid_duplicate"
    REVISE = "revise"
    VERIFY = "verify"
    CONVERGE = "converge"
    SUBMIT_READY = "submit_ready"


class IntentStatus(str, Enum):
    ACTIVE = "active"
    COMPLETE = "complete"
    BLOCKED = "blocked"
    SUPERSEDED = "superseded"


class QualityRelation(str, Enum):
    """Evidence-grounded relation between two execution snapshots."""

    INITIAL = "initial"
    IMPROVED = "improved"
    REGRESSED = "regressed"
    MIXED = "mixed"
    INFORMATIVE = "informative"
    UNCHANGED = "unchanged"


_SPACE_RE = re.compile(r"\s+")
def normalize_semantic_text(value: Any) -> str:
    """Normalize wording without pretending to perform semantic inference.

    The conservative normalizer intentionally preserves most words. It only
    removes formatting noise only, so identifiers, ports, versions, and numeric
    requirements remain distinct. Hard duplicate decisions must not guess which
    numbers are semantically volatile.
    """

    text = _SPACE_RE.sub(" ", str(value or "").strip().lower())
    return text


def stable_fingerprint(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def normalized_scope(values: Iterable[Any] = ()) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        values = (values,)
    return tuple(sorted(dict.fromkeys(
        normalize_semantic_text(item) for item in values if str(item or "").strip()
    )))


def _check_identity(value: Any) -> str:
    if isinstance(value, Mapping):
        value = value.get("command") or value.get("check") or value.get("id") or value
    return normalize_semantic_text(value)


@dataclass(frozen=True)
class ExecutionQuality:
    """Compact, domain-neutral quality evidence for one live artifact.

    Artifact churn is intentionally excluded from quality. A snapshot improves
    only through a valid deliverable, covered requirements, or verification
    outcomes. This prevents Gate from rewarding edits that merely create a new
    fingerprint or discover another failing check.
    """

    artifact_fingerprint: Optional[str] = None
    patch_state: str = "unknown"
    patch_valid: bool = True
    requirements_covered: Tuple[str, ...] = ()
    requirements_remaining: Tuple[str, ...] = ()
    passed_checks: Tuple[str, ...] = ()
    failed_checks: Tuple[str, ...] = ()
    coverage_complete: bool = False
    validation_passed: bool = False

    @classmethod
    def from_execution(cls, execution: Mapping[str, Any]) -> "ExecutionQuality":
        def normalized(values: Any) -> Tuple[str, ...]:
            return tuple(sorted(dict.fromkeys(
                item for item in (_check_identity(value) for value in (values or ()))
                if item
            )))

        failure_type = normalize_semantic_text(execution.get("failure_type"))
        validation_status = normalize_semantic_text(
            execution.get("validation_status")
        )
        return cls(
            artifact_fingerprint=str(
                execution.get("artifact_fingerprint")
                or execution.get("repo_revision")
                or ""
            ) or None,
            patch_state=normalize_semantic_text(
                execution.get("patch_state") or "unknown"
            ),
            patch_valid=bool(execution.get("patch_valid", True)),
            requirements_covered=normalized(
                execution.get("requirements_covered")
            ),
            requirements_remaining=normalized(
                execution.get("requirements_remaining")
            ),
            passed_checks=normalized(execution.get("passed_checks")),
            failed_checks=normalized(execution.get("failed_checks")),
            coverage_complete=bool(execution.get("coverage_complete")),
            validation_passed=bool(
                validation_status == "passed" or failure_type == "ready"
            ),
        )

    @property
    def has_valid_deliverable(self) -> bool:
        return self.patch_state == "nonempty" and self.patch_valid

    @property
    def ready(self) -> bool:
        return bool(
            self.has_valid_deliverable
            and self.coverage_complete
            and self.validation_passed
            and not self.requirements_remaining
            and not self.failed_checks
        )

    @property
    def unresolved(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(
            (*self.requirements_remaining, *self.failed_checks)
        ))

    @property
    def near_miss(self) -> bool:
        if not self.has_valid_deliverable or self.ready or not self.unresolved:
            return False
        resolved_count = len(self.requirements_covered) + len(self.passed_checks)
        unresolved_count = len(self.unresolved)
        total = resolved_count + unresolved_count
        return bool(
            resolved_count
            and unresolved_count <= max(2, (total + 3) // 4)
        )

    def relation_to(self, previous: Optional["ExecutionQuality"]) -> QualityRelation:
        if previous is None:
            return QualityRelation.INITIAL
        gains = bool(
            (self.has_valid_deliverable and not previous.has_valid_deliverable)
            or (self.coverage_complete and not previous.coverage_complete)
            or (self.validation_passed and not previous.validation_passed)
            or set(self.requirements_covered).difference(
                previous.requirements_covered
            )
            or set(previous.requirements_remaining).difference(
                self.requirements_remaining
            )
            or set(self.passed_checks).intersection(previous.failed_checks)
            or (
                set(self.passed_checks).difference(previous.passed_checks)
                and not set(self.failed_checks).difference(previous.failed_checks)
            )
        )
        losses = bool(
            (previous.has_valid_deliverable and not self.has_valid_deliverable)
            or (previous.coverage_complete and not self.coverage_complete)
            or (previous.validation_passed and not self.validation_passed)
            or set(previous.requirements_covered).difference(
                self.requirements_covered
            )
            or set(self.requirements_remaining).difference(
                previous.requirements_remaining
            )
            or set(self.failed_checks).intersection(previous.passed_checks)
            or set(self.failed_checks).difference(previous.failed_checks)
        )
        if gains and losses:
            return QualityRelation.MIXED
        if gains:
            return QualityRelation.IMPROVED
        if losses:
            return QualityRelation.REGRESSED
        if (
            self.artifact_fingerprint != previous.artifact_fingerprint
            or self.failed_checks != previous.failed_checks
            or self.passed_checks != previous.passed_checks
        ):
            return QualityRelation.INFORMATIVE
        return QualityRelation.UNCHANGED

    def dominates(self, previous: Optional["ExecutionQuality"]) -> bool:
        return self.relation_to(previous) in {
            QualityRelation.INITIAL,
            QualityRelation.IMPROVED,
        }


@dataclass(frozen=True)
class ControlProposal:
    branch_id: str
    action: str
    intent: str = ""
    scope: Tuple[str, ...] = ()
    repo_revision: Optional[str] = None
    artifact_fingerprint: Optional[str] = None
    evidence_ids: Tuple[str, ...] = ()
    validation_failure_ids: Tuple[str, ...] = ()
    requirements_remaining: Tuple[str, ...] = ()
    patch_state: str = "unknown"
    patch_valid: bool = True
    budget_remaining: Optional[int] = None
    worker_steps_used: int = 0
    worker_step_limit: int = 15
    progress_markers: Tuple[str, ...] = ()
    quality: Optional[ExecutionQuality] = None
    continuation_chunks_used: int = 0
    continuation_chunk_limit: int = 0
    blocked: bool = False
    completed: bool = False

    @property
    def normalized_intent(self) -> str:
        return normalize_semantic_text(self.intent)

    @property
    def normalized_scope(self) -> Tuple[str, ...]:
        return normalized_scope(self.scope)

    @property
    def intent_fingerprint(self) -> str:
        """Identify semantic work independently from mutable artifact state."""
        return stable_fingerprint(
            self.normalized_intent,
            self.normalized_scope,
        )


@dataclass(frozen=True)
class ControlDirective:
    phase: DirectivePhase
    action: DirectiveAction
    recommended_action: DirectiveAction
    branch_id: str
    gate_version: int
    reason_codes: Tuple[str, ...] = ()
    intent_fingerprint: Optional[str] = None
    reusable_evidence_ids: Tuple[str, ...] = ()
    blocking_evidence_ids: Tuple[str, ...] = ()
    blocking_intent_id: Optional[str] = None
    delegation_step_allowance: int = 0
    requirements_remaining: Tuple[str, ...] = ()
    repo_revision: Optional[str] = None
    artifact_fingerprint: Optional[str] = None
    preferred_artifact_fingerprint: Optional[str] = None
    quality_relation: Optional[str] = None
    convergence_focus: Tuple[str, ...] = ()
    enforced: bool = False

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["phase"] = self.phase.value
        data["action"] = self.action.value
        data["recommended_action"] = self.recommended_action.value
        data["reason_codes"] = list(self.reason_codes)
        data["reusable_evidence_ids"] = list(self.reusable_evidence_ids)
        data["blocking_evidence_ids"] = list(self.blocking_evidence_ids)
        data["requirements_remaining"] = list(self.requirements_remaining)
        data["convergence_focus"] = list(self.convergence_focus)
        return data

    def render(self) -> str:
        reasons = ",".join(self.reason_codes) or "none"
        reusable = ",".join(self.reusable_evidence_ids[:8]) or "none"
        blocking = ",".join(self.blocking_evidence_ids[:8]) or "none"
        missing = "; ".join(self.requirements_remaining[:8]) or "none"
        focus = "; ".join(self.convergence_focus[:8]) or "none"
        return (
            "[Gate directive]\n"
            f"phase={self.phase.value} action={self.action.value} "
            f"recommended={self.recommended_action.value} enforced={self.enforced}\n"
            f"reasons={reasons}\n"
            f"missing_requirements={missing}\n"
            f"reusable_evidence={reusable}\n"
            f"blocking_evidence={blocking}\n"
            f"quality_relation={self.quality_relation or 'unknown'} "
            f"preferred_artifact={self.preferred_artifact_fingerprint or 'none'}\n"
            f"convergence_focus={focus}\n"
            f"delegation_step_allowance={self.delegation_step_allowance}"
        )


@dataclass
class IntentRecord:
    intent_id: str
    fingerprint: str
    branch_id: str
    action: str
    normalized_intent: str
    scope: Tuple[str, ...]
    repo_revision: Optional[str]
    artifact_fingerprint: Optional[str]
    status: IntentStatus = IntentStatus.ACTIVE
    evidence_ids: Tuple[str, ...] = ()
    progress_markers: Tuple[str, ...] = ()
    quality: Optional[ExecutionQuality] = None
    created_version: int = 0
    updated_version: int = 0


@dataclass
class GateDecisionState:
    version: int = 0
    intents: Dict[str, IntentRecord] = field(default_factory=dict)
    branch_ready: Dict[str, str] = field(default_factory=dict)
    latest_directives: Dict[str, ControlDirective] = field(default_factory=dict)
    branch_best_quality: Dict[str, ExecutionQuality] = field(default_factory=dict)


class GateControlPlane:
    """Pure deterministic policy engine owned by the task-level Gate writer."""

    def __init__(self, mode: GateControlMode | str = GateControlMode.OFF):
        self.mode = GateControlMode(str(getattr(mode, "value", mode)).lower())
        self.state = GateDecisionState()

    def set_mode(self, mode: GateControlMode | str) -> None:
        self.mode = GateControlMode(str(getattr(mode, "value", mode)).lower())

    def _effective(self, recommended: DirectiveAction) -> DirectiveAction:
        if self.mode == GateControlMode.ENFORCE:
            return recommended
        return DirectiveAction.APPROVE

    def _directive(
        self,
        proposal: ControlProposal,
        *,
        phase: DirectivePhase,
        recommended: DirectiveAction,
        reasons: Iterable[str],
        reusable_evidence_ids: Iterable[str] = (),
        blocking_evidence_ids: Iterable[str] = (),
        blocking_intent_id: Optional[str] = None,
        allowance: int = 0,
        preferred_artifact_fingerprint: Optional[str] = None,
        quality_relation: Optional[QualityRelation | str] = None,
        convergence_focus: Iterable[str] = (),
    ) -> ControlDirective:
        self.state.version += 1
        directive = ControlDirective(
            phase=phase,
            action=self._effective(recommended),
            recommended_action=recommended,
            branch_id=proposal.branch_id,
            gate_version=self.state.version,
            reason_codes=tuple(dict.fromkeys(str(item) for item in reasons if item)),
            intent_fingerprint=(
                proposal.intent_fingerprint if proposal.normalized_intent else None
            ),
            reusable_evidence_ids=tuple(dict.fromkeys(reusable_evidence_ids)),
            blocking_evidence_ids=tuple(dict.fromkeys(blocking_evidence_ids)),
            blocking_intent_id=blocking_intent_id,
            delegation_step_allowance=max(0, int(allowance)),
            requirements_remaining=proposal.requirements_remaining,
            repo_revision=proposal.repo_revision,
            artifact_fingerprint=proposal.artifact_fingerprint,
            preferred_artifact_fingerprint=preferred_artifact_fingerprint,
            quality_relation=(
                str(getattr(quality_relation, "value", quality_relation))
                if quality_relation is not None else None
            ),
            convergence_focus=tuple(dict.fromkeys(
                str(item) for item in convergence_focus if str(item)
            )),
            enforced=self.mode == GateControlMode.ENFORCE,
        )
        self.state.latest_directives[proposal.branch_id] = directive
        return directive

    def preflight(self, proposal: ControlProposal) -> ControlDirective:
        action = normalize_semantic_text(proposal.action)
        if self.mode == GateControlMode.OFF:
            return self._directive(
                proposal,
                phase=DirectivePhase.OBSERVE,
                recommended=DirectiveAction.APPROVE,
                reasons=("control_off",),
            )

        if action == "submit":
            return self.submit_readiness(proposal)

        if action not in {"delegate_task", "delegate", "execute", "act"}:
            return self._directive(
                proposal,
                phase=DirectivePhase.ACT,
                recommended=DirectiveAction.APPROVE,
                reasons=("non_delegation_action",),
            )

        ready_peer = next(
            (
                branch_id
                for branch_id, fingerprint in self.state.branch_ready.items()
                if branch_id != proposal.branch_id
                and proposal.artifact_fingerprint
                and fingerprint == proposal.artifact_fingerprint
            ),
            None,
        )
        if ready_peer is not None:
            return self._directive(
                proposal,
                phase=DirectivePhase.CONVERGE,
                recommended=DirectiveAction.CONVERGE,
                reasons=("identical_ready_artifact",),
                blocking_intent_id=f"ready:{ready_peer}",
            )

        fingerprint = proposal.intent_fingerprint
        exact = [
            record
            for record in self.state.intents.values()
            if record.fingerprint == fingerprint
            and record.status in {IntentStatus.ACTIVE, IntentStatus.COMPLETE}
        ]
        peer = next(
            (record for record in exact if record.branch_id != proposal.branch_id),
            None,
        )
        local = next(
            (record for record in exact if record.branch_id == proposal.branch_id),
            None,
        )
        scope_peer = next(
            (
                record
                for record in self.state.intents.values()
                if record.branch_id != proposal.branch_id
                and record.status in {IntentStatus.ACTIVE, IntentStatus.COMPLETE}
                and proposal.normalized_scope
                and record.scope == proposal.normalized_scope
            ),
            None,
        )
        # Cross-branch portfolio control requires a structured, non-empty scope.
        # Intent text alone is too broad for safe dedupe across arbitrary domains.
        if peer is not None and proposal.normalized_scope:
            same_artifact = bool(
                proposal.artifact_fingerprint
                and peer.artifact_fingerprint == proposal.artifact_fingerprint
            )
            if peer.status == IntentStatus.COMPLETE and peer.evidence_ids:
                recommended = (
                    DirectiveAction.REUSE_EVIDENCE
                    if same_artifact else DirectiveAction.REQUEST_NOVELTY
                )
            else:
                recommended = DirectiveAction.AVOID_DUPLICATE
            reasons = ["exact_peer_intent_match", "novelty_required"]
            if peer.status == IntentStatus.COMPLETE and not same_artifact:
                reasons.append("peer_evidence_artifact_mismatch")
            return self._directive(
                proposal,
                phase=DirectivePhase.CONVERGE,
                recommended=recommended,
                reasons=reasons,
                reusable_evidence_ids=(peer.evidence_ids if same_artifact else ()),
                blocking_intent_id=peer.intent_id,
            )
        if scope_peer is not None:
            return self._directive(
                proposal,
                phase=DirectivePhase.CONVERGE,
                recommended=DirectiveAction.REQUEST_NOVELTY,
                reasons=("peer_scope_already_covered", "novelty_required"),
                blocking_intent_id=scope_peer.intent_id,
            )
        if local is not None and local.status == IntentStatus.ACTIVE:
            remaining = max(
                0,
                min(
                    proposal.worker_step_limit - proposal.worker_steps_used,
                    proposal.budget_remaining
                    if proposal.budget_remaining is not None
                    else proposal.worker_step_limit,
                ),
            )
            return self._directive(
                proposal,
                phase=DirectivePhase.ACT,
                recommended=(
                    DirectiveAction.CONTINUE_WORKER
                    if remaining > 0 else DirectiveAction.REVISE
                ),
                reasons=("exact_local_intent_active",),
                blocking_intent_id=local.intent_id,
                allowance=remaining,
            )

        intent_id = f"intent:{fingerprint[:20]}:{proposal.branch_id}"
        self.state.intents[intent_id] = IntentRecord(
            intent_id=intent_id,
            fingerprint=fingerprint,
            branch_id=proposal.branch_id,
            action=proposal.action,
            normalized_intent=proposal.normalized_intent,
            scope=proposal.normalized_scope,
            repo_revision=proposal.repo_revision,
            artifact_fingerprint=proposal.artifact_fingerprint,
            progress_markers=(
                (f"artifact:{proposal.artifact_fingerprint}",)
                if proposal.artifact_fingerprint else ()
            ),
            quality=proposal.quality,
            created_version=self.state.version + 1,
            updated_version=self.state.version + 1,
        )
        remaining = max(
            0,
            min(
                proposal.worker_step_limit,
                proposal.budget_remaining
                if proposal.budget_remaining is not None
                else proposal.worker_step_limit,
            ),
        )
        reasons = ["novel_intent"]
        if peer is not None and not proposal.normalized_scope:
            reasons.append("cross_branch_dedupe_skipped_without_scope")
        return self._directive(
            proposal,
            phase=DirectivePhase.ACT,
            recommended=DirectiveAction.APPROVE,
            reasons=reasons,
            blocking_intent_id=intent_id,
            allowance=remaining,
        )

    def observe_result(
        self,
        proposal: ControlProposal,
        *,
        intent_id: Optional[str] = None,
    ) -> ControlDirective:
        record = self.state.intents.get(str(intent_id or ""))
        if record is None and proposal.normalized_intent:
            record = next(
                (
                    item for item in self.state.intents.values()
                    if item.fingerprint == proposal.intent_fingerprint
                    and item.branch_id == proposal.branch_id
                ),
                None,
            )
        prior_progress = set(record.progress_markers if record is not None else ())
        new_progress = tuple(
            item for item in proposal.progress_markers if item not in prior_progress
        )
        prior_quality = record.quality if record is not None else None
        relation = (
            proposal.quality.relation_to(prior_quality)
            if proposal.quality is not None else None
        )
        best_quality = self.state.branch_best_quality.get(proposal.branch_id)
        if proposal.quality is not None and proposal.quality.dominates(best_quality):
            best_quality = proposal.quality
            self.state.branch_best_quality[proposal.branch_id] = proposal.quality
        if record is not None:
            if proposal.completed:
                record.status = IntentStatus.COMPLETE
            elif proposal.blocked:
                record.status = IntentStatus.BLOCKED
            else:
                record.status = IntentStatus.ACTIVE
            record.evidence_ids = tuple(dict.fromkeys(
                (*record.evidence_ids, *proposal.evidence_ids)
            ))
            record.progress_markers = tuple(dict.fromkeys(
                (*record.progress_markers, *proposal.progress_markers)
            ))
            record.quality = proposal.quality or record.quality
            record.artifact_fingerprint = proposal.artifact_fingerprint
            record.repo_revision = proposal.repo_revision
            record.updated_version = self.state.version + 1

        if proposal.completed:
            return self.submit_readiness(proposal)
        if proposal.blocked and not (
            proposal.quality is not None and proposal.quality.near_miss
        ):
            blocked_reasons: Tuple[str, ...] = ("worker_blocked",)
            if relation == QualityRelation.REGRESSED and best_quality is not None:
                blocked_reasons = (
                    "worker_blocked",
                    "quality_regressed",
                    "restore_best_artifact",
                )
            return self._directive(
                proposal,
                phase=(
                    DirectivePhase.CONVERGE
                    if "restore_best_artifact" in blocked_reasons
                    else DirectivePhase.ACT
                ),
                recommended=DirectiveAction.REVISE,
                reasons=blocked_reasons,
                preferred_artifact_fingerprint=(
                    best_quality.artifact_fingerprint if best_quality else None
                ),
                quality_relation=relation,
            )
        if record is None:
            return self._directive(
                proposal,
                phase=DirectivePhase.ACT,
                recommended=DirectiveAction.REVISE,
                reasons=("intent_lineage_missing",),
            )

        remaining_in_chunk = max(
            0,
            min(
                proposal.worker_step_limit - proposal.worker_steps_used,
                proposal.budget_remaining
                if proposal.budget_remaining is not None
                else proposal.worker_step_limit,
            ),
        )
        has_progress = (
            relation in {QualityRelation.INITIAL, QualityRelation.IMPROVED}
            if relation is not None else bool(new_progress)
        )
        if relation == QualityRelation.REGRESSED:
            return self._directive(
                proposal,
                phase=DirectivePhase.CONVERGE,
                recommended=DirectiveAction.REVISE,
                reasons=("quality_regressed", "restore_best_artifact"),
                preferred_artifact_fingerprint=(
                    best_quality.artifact_fingerprint if best_quality else None
                ),
                quality_relation=relation,
                convergence_focus=proposal.quality.unresolved,
            )
        if proposal.quality is not None and proposal.quality.near_miss:
            branch_budget = max(0, int(proposal.budget_remaining or 0))
            near_miss_allowance = remaining_in_chunk
            renewal_reason: Tuple[str, ...] = ()
            if (
                near_miss_allowance <= 0
                and branch_budget > 0
                and proposal.continuation_chunks_used
                < proposal.continuation_chunk_limit
            ):
                near_miss_allowance = min(
                    proposal.worker_step_limit,
                    branch_budget,
                )
                renewal_reason = ("delegation_chunk_renewed",)
            return self._directive(
                proposal,
                phase=DirectivePhase.CONVERGE,
                recommended=(
                    DirectiveAction.CONTINUE_WORKER
                    if near_miss_allowance > 0 else DirectiveAction.REVISE
                ),
                reasons=("near_miss", "focused_repair", *renewal_reason),
                allowance=near_miss_allowance,
                preferred_artifact_fingerprint=(
                    best_quality.artifact_fingerprint if best_quality else None
                ),
                quality_relation=relation,
                convergence_focus=proposal.quality.unresolved,
            )
        peer_best = next(
            (
                quality
                for branch_id, quality in self.state.branch_best_quality.items()
                if branch_id != proposal.branch_id
                and proposal.quality is not None
                and quality.dominates(proposal.quality)
            ),
            None,
        )
        if (
            peer_best is not None
            and relation in {
                QualityRelation.UNCHANGED,
                QualityRelation.INFORMATIVE,
                QualityRelation.MIXED,
            }
        ):
            return self._directive(
                proposal,
                phase=DirectivePhase.CONVERGE,
                recommended=DirectiveAction.REVISE,
                reasons=("peer_quality_leads", "hypothesis_novelty_required"),
                preferred_artifact_fingerprint=(
                    best_quality.artifact_fingerprint if best_quality else None
                ),
                quality_relation=relation,
                convergence_focus=(
                    proposal.quality.unresolved if proposal.quality else ()
                ),
            )
        if has_progress and remaining_in_chunk > 0:
            return self._directive(
                proposal,
                phase=DirectivePhase.ACT,
                recommended=DirectiveAction.CONTINUE_WORKER,
                reasons=("monotonic_progress", "same_intent"),
                allowance=remaining_in_chunk,
                preferred_artifact_fingerprint=(
                    best_quality.artifact_fingerprint if best_quality else None
                ),
                quality_relation=relation,
            )
        branch_budget = max(0, int(proposal.budget_remaining or 0))
        if (
            has_progress
            and remaining_in_chunk <= 0
            and branch_budget > 0
            and proposal.continuation_chunks_used
            < proposal.continuation_chunk_limit
        ):
            return self._directive(
                proposal,
                phase=DirectivePhase.ACT,
                recommended=DirectiveAction.CONTINUE_WORKER,
                reasons=(
                    "monotonic_progress",
                    "same_intent",
                    "delegation_chunk_renewed",
                ),
                allowance=min(proposal.worker_step_limit, branch_budget),
                preferred_artifact_fingerprint=(
                    best_quality.artifact_fingerprint if best_quality else None
                ),
                quality_relation=relation,
            )
        reasons = ["no_measurable_progress"]
        if relation in {QualityRelation.INFORMATIVE, QualityRelation.MIXED}:
            reasons = [f"quality_{relation.value}", "replan_from_evidence"]
        if has_progress and remaining_in_chunk <= 0:
            reasons = ["delegation_chunk_exhausted"]
            if branch_budget <= 0:
                reasons.append("branch_budget_exhausted")
            elif (
                proposal.continuation_chunks_used
                >= proposal.continuation_chunk_limit
            ):
                reasons.append("continuation_chunk_limit_reached")
        return self._directive(
            proposal,
            phase=DirectivePhase.ACT,
            recommended=DirectiveAction.REVISE,
            reasons=reasons,
            preferred_artifact_fingerprint=(
                best_quality.artifact_fingerprint if best_quality else None
            ),
            quality_relation=relation,
            convergence_focus=(
                proposal.quality.unresolved if proposal.quality else ()
            ),
        )

    def submit_readiness(self, proposal: ControlProposal) -> ControlDirective:
        reasons = []
        if proposal.patch_state != "nonempty":
            reasons.append("deliverable_missing")
        if not proposal.patch_valid:
            reasons.append("deliverable_invalid")
        if proposal.requirements_remaining:
            reasons.append("requirements_remaining")
        if proposal.validation_failure_ids:
            reasons.append("unresolved_validation_failure")
        if not proposal.repo_revision or not proposal.artifact_fingerprint:
            reasons.append("artifact_identity_missing")
        if not proposal.evidence_ids:
            reasons.append("current_artifact_verification_missing")
        if reasons:
            return self._directive(
                proposal,
                phase=DirectivePhase.VERIFY,
                recommended=(
                    DirectiveAction.REVISE
                    if {
                        "deliverable_missing",
                        "deliverable_invalid",
                        "unresolved_validation_failure",
                    }.intersection(reasons)
                    else DirectiveAction.VERIFY
                ),
                reasons=reasons,
                blocking_evidence_ids=proposal.validation_failure_ids,
            )
        self.state.branch_ready[proposal.branch_id] = str(
            proposal.artifact_fingerprint
        )
        return self._directive(
            proposal,
            phase=DirectivePhase.SUBMIT,
            recommended=DirectiveAction.SUBMIT_READY,
            reasons=("deliverable_ready", "evidence_fresh"),
        )

    def current_directive(self, branch_id: str) -> Optional[ControlDirective]:
        return self.state.latest_directives.get(str(branch_id))
