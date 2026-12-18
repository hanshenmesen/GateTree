"""Single-writer evidence Gate with deterministic safety and optional LLM routing."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from src.shared_lessons import SharedLessons, VALID_TYPES
from src.planning import PlanRegulator

from .active_observer import observe_execution
from .control import (
    ControlDirective,
    ControlProposal,
    DirectiveAction,
    ExecutionQuality,
    GateControlMode,
    GateControlPlane,
    normalize_semantic_text,
    stable_fingerprint,
)
from .models import GateCapsuleMetadata, MemoryRecord, MemoryStatus
from .llm_selector import LLMGateSelector
from .llm_submit_judge import LLMSubmitJudge, LLMSubmitJudgment
from .port import BranchGatePort
from .task_ledger import TaskLedger


_EVIDENCE_REQUIRED = {"FACT", "OBSERVED", "PATCH_SUMMARY"}
_WEAK_EVIDENCE = ("tbd", "pending", "unverified", "not verified", "should work", "will verify")
_MAX_STICKY_EVIDENCE_RECORDS = 3
_PATH_RE = re.compile(r"\b[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\b")
_RELATION_RE = re.compile(
    r"^(?P<subject>.+?)\s*(?:=|\bis\b|\bare\b|\bwas\b|\bwere\b|"
    r"\breturns?\b|\bpasses?\b|\bfails?\b)\s*.+$",
    re.IGNORECASE,
)
def _normalize(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _evidence_refs(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, dict):
        direct = value.get("id") or value.get("ref") or value.get("evidence_id")
        if direct:
            return (str(direct).strip(),)
        return tuple(f"{key}={value[key]}" for key in sorted(value))
    return tuple(str(item).strip() for item in value if str(item).strip())


def _scope_refs(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = (value,)
    elif isinstance(value, Mapping):
        values = value.values()
    else:
        try:
            values = tuple(value)
        except TypeError:
            values = (value,)
    return tuple(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))


def _patch_evidence(content: str) -> tuple[str, ...]:
    fields = [
        part.strip()
        for part in str(content).replace("\n", "|").replace(";", "|").split("|")
        if part.strip()
    ]
    for part in fields:
        part = part.strip()
        if "=" not in part:
            continue
        field_name, evidence = [item.strip() for item in part.split("=", 1)]
        if field_name.lower() in {"evidence", "check", "result", "outcome"}:
            low = evidence.lower()
            if evidence and not any(marker in low for marker in _WEAK_EVIDENCE):
                return (f"embedded:{evidence}",)
    return ()


def _execution_progress_markers(quality: ExecutionQuality) -> tuple[str, ...]:
    """Reduce execution output to semantic, quality-bearing progress markers.

    Record identifiers are deliberately excluded: a newly allocated ID is not
    progress unless it represents a new artifact, validation state, covered
    requirement, or deliverable state.
    """

    markers: List[str] = []
    artifact = str(quality.artifact_fingerprint or "").strip()
    for check in quality.passed_checks:
        semantic = ("pass", check, artifact)
        markers.append(f"validation:{stable_fingerprint(*semantic)[:24]}")

    for requirement in quality.requirements_covered:
        markers.append(f"requirement_covered:{requirement}")

    if quality.has_valid_deliverable:
        markers.append(f"deliverable:valid:{artifact}")
    if quality.coverage_complete:
        markers.append(f"coverage_complete:{artifact}")
    if quality.validation_passed:
        markers.append(f"validation_passed:{artifact}")

    return tuple(dict.fromkeys(markers))


class ContextGate:
    """Rule-driven context gate with a ``SharedLessons``-compatible surface."""

    def __init__(
        self,
        shared_lessons: Optional[Any] = None,
        *,
        task_id: Optional[str] = None,
        audit_path: Optional[Path | str] = None,
        clock: Callable[[], float] = time.time,
        require_evidence: bool = True,
        control_mode: GateControlMode | str = GateControlMode.OFF,
    ):
        if isinstance(shared_lessons, str) and task_id is None:
            task_id, shared_lessons = shared_lessons, None
        if shared_lessons is None:
            if not task_id:
                raise ValueError("task_id is required when shared_lessons is omitted")
            shared_lessons = SharedLessons(task_id=str(task_id))
        self.shared_lessons = shared_lessons
        self.task_id = str(task_id or getattr(shared_lessons, "task_id", ""))
        self._clock = clock
        self.require_evidence = bool(require_evidence)
        self._control = GateControlPlane(control_mode)
        self._lock = asyncio.Lock()
        self._records: List[MemoryRecord] = []
        self._audit: List[Dict[str, Any]] = []
        self._version = 0
        self._sequence = 0
        self._branch_revisions: Dict[str, str] = {}
        self._capsule_sequence = 0
        self._capsules: List[GateCapsuleMetadata] = []
        self._delivery_cursors: Dict[tuple[str, str, str], int] = {}
        self._delivery_receipts: Dict[tuple[str, str, str], set[int]] = {}
        self._delivery_task_events: Dict[tuple[str, str, str], int] = {}
        self._released_branch_budget: Dict[str, int] = {}
        self._released_branch_budget_total: Dict[str, int] = {}
        self._audit_path = Path(audit_path) if audit_path else None
        self._last_coalescible_audit_fingerprint: Optional[str] = None
        self._coalesced_audit_count = 0
        self.task_ledger = TaskLedger(clock=clock, on_change=self._on_task_change)
        # Cross-branch feasibility state belongs to the same hub as evidence.
        self.plan_regulator = PlanRegulator()

    @property
    def version(self) -> int:
        return self._version

    @property
    def records(self) -> tuple[MemoryRecord, ...]:
        return tuple(self._records)

    @property
    def audit_events(self) -> tuple[Dict[str, Any], ...]:
        return tuple(dict(event) for event in self._audit)

    @property
    def capsule_metadata(self) -> tuple[GateCapsuleMetadata, ...]:
        return tuple(self._capsules)

    def latest_repo_revision(self, branch_id: Optional[str]) -> Optional[str]:
        if branch_id is None:
            return None
        return self._branch_revisions.get(str(branch_id))

    @property
    def control_mode(self) -> str:
        return self._control.mode.value

    @property
    def decision_state(self):
        return self._control.state

    def set_control_mode(self, mode: GateControlMode | str) -> None:
        """Atomically switch policy behavior without rewriting evidence/results."""

        previous = self._control.mode.value
        self._control.set_mode(mode)
        self._append_audit(
            "CONTROL_MODE_CHANGED",
            previous=previous,
            current=self._control.mode.value,
        )

    async def release_portfolio_budget(
        self,
        *,
        branch_id: str,
        steps: int,
    ) -> int:
        """Return unused branch steps to the task portfolio exactly once."""

        branch = str(branch_id)
        released = max(0, int(steps))
        if not released:
            return 0
        async with self._lock:
            previous = self._released_branch_budget_total.get(branch, 0)
            delta = max(0, released - previous)
            self._released_branch_budget_total[branch] = max(previous, released)
            self._released_branch_budget[branch] = (
                self._released_branch_budget.get(branch, 0) + delta
            )
            if delta:
                self._append_audit(
                    "PORTFOLIO_BUDGET_RELEASED",
                    branch_id=branch,
                    steps=delta,
                )
            return delta

    async def claim_portfolio_budget(
        self,
        *,
        branch_id: str,
        steps: int,
    ) -> int:
        """Claim peer-released steps without increasing the task-wide budget."""

        branch = str(branch_id)
        needed = max(0, int(steps))
        if not needed:
            return 0
        claimed = 0
        async with self._lock:
            for donor in sorted(self._released_branch_budget):
                if donor == branch or claimed >= needed:
                    continue
                available = self._released_branch_budget[donor]
                take = min(available, needed - claimed)
                if take:
                    self._released_branch_budget[donor] -= take
                    claimed += take
            if claimed:
                self._append_audit(
                    "PORTFOLIO_BUDGET_CLAIMED",
                    branch_id=branch,
                    steps=claimed,
                )
        return claimed

    def evidence_ids(
        self,
        branch_id: Optional[str] = None,
        repo_revision: Optional[str] = None,
    ) -> tuple[str, ...]:
        effective_revision = repo_revision or self.latest_repo_revision(branch_id)
        visible = self._select(
            role="planner",
            branch_id=branch_id,
            repo_revision=effective_revision,
            current_task=None,
            window_tokens=1_000_000,
        )
        ids = []
        for record in visible:
            ids.append(record.record_id)
            ids.extend(record.evidence_refs)
        return tuple(dict.fromkeys(ids))

    def evidence_metadata(
        self,
        branch_id: Optional[str] = None,
        repo_revision: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Return typed/scope metadata suitable for ``PlanRegulator.review``."""

        effective_revision = repo_revision or self.latest_repo_revision(branch_id)
        visible = self._select(
            role="planner",
            branch_id=branch_id,
            repo_revision=effective_revision,
            current_task=None,
            window_tokens=1_000_000,
        )
        metadata: Dict[str, Dict[str, Any]] = {}
        for record in visible:
            scopes = tuple(
                item
                for item in (
                    record.branch_id,
                    record.repo_revision,
                    record.task_instruction,
                    *record.evidence_scope,
                )
                if item
            )
            details = {
                "type": record.type,
                "scope": scopes,
                "branch_id": record.branch_id,
                "repo_revision": record.repo_revision,
                "artifact_fingerprint": record.artifact_fingerprint,
            }
            metadata[record.record_id] = dict(details)
            for evidence_id in record.evidence_refs:
                metadata[evidence_id] = dict(details)
        return metadata

    def verification_ids(
        self,
        branch_id: Optional[str] = None,
        repo_revision: Optional[str] = None,
        *,
        local_only: bool = False,
        artifact_fingerprint: Optional[str] = None,
        require_scoped: bool = False,
    ) -> tuple[str, ...]:
        revision = repo_revision or self.latest_repo_revision(branch_id)
        visible = self._select(
            role="planner",
            branch_id=branch_id,
            repo_revision=revision,
            current_task=None,
            window_tokens=1_000_000,
        )
        return tuple(
            record.record_id
            for record in visible
            if record.type == "OBSERVED"
            and record.source == "gate_observation"
            and record.message_kind == "verification"
            and bool(record.evidence_refs)
            and (
                artifact_fingerprint is None
                or record.artifact_fingerprint == str(artifact_fingerprint)
            )
            and (not require_scoped or bool(record.evidence_scope))
            and (
                not local_only
                or branch_id is not None and record.branch_id == str(branch_id)
            )
        )

    def unresolved_validation_failure_ids(
        self,
        branch_id: Optional[str] = None,
        repo_revision: Optional[str] = None,
    ) -> tuple[str, ...]:
        """Return current-revision validation failures not covered by a later pass."""
        branch = str(branch_id) if branch_id is not None else None
        revision = repo_revision or self.latest_repo_revision(branch)
        if branch is None:
            return ()

        local = [
            record
            for record in self._records
            if record.status == MemoryStatus.ACTIVE
            and record.branch_id == branch
            and (revision is None or record.repo_revision == revision)
            and record.source == "gate_observation"
            and bool(record.evidence_refs)
        ]
        failures = [
            record
            for record in local
            if record.type == "FAIL"
            and record.message_kind in {"regression_failure", "validation_failure"}
        ]
        passes = [
            record
            for record in local
            if record.type == "OBSERVED"
            and record.message_kind == "verification"
        ]

        def covers(failure: MemoryRecord, passed: MemoryRecord) -> bool:
            failure_commands = {
                item for item in failure.evidence_scope
                if item.startswith("verification-command:")
            }
            passed_commands = {
                item for item in passed.evidence_scope
                if item.startswith("verification-command:")
            }
            if failure_commands.intersection(passed_commands):
                return True

            failure_paths = [
                item for item in failure.evidence_scope
                if not item.startswith("verification-command:")
            ]
            passed_paths = [
                item for item in passed.evidence_scope
                if not item.startswith("verification-command:")
            ]
            if not failure_paths or not passed_paths:
                return False
            failed_target = failure_paths[0].rstrip("/")
            passed_target = passed_paths[0].rstrip("/")
            return (
                failed_target == passed_target
                or failed_target.startswith(passed_target + "/")
            )

        unresolved = []
        for failure in failures:
            resolved = any(
                passed.sequence > failure.sequence
                and covers(failure, passed)
                for passed in passes
            )
            if not resolved:
                unresolved.append(failure.record_id)
        return tuple(unresolved)

    def unresolved_regression_failure_ids(
        self,
        branch_id: Optional[str] = None,
        repo_revision: Optional[str] = None,
    ) -> tuple[str, ...]:
        """Backward-compatible alias for the generalized validation query."""
        return self.unresolved_validation_failure_ids(
            branch_id=branch_id,
            repo_revision=repo_revision,
        )

    @property
    def feature_flags(self) -> Dict[str, bool]:
        return getattr(self.shared_lessons, "feature_flags", {})

    def branch_port(self, branch_id: str) -> BranchGatePort:
        return BranchGatePort(self, branch_id)

    def _bump(self) -> int:
        self._version += 1
        return self._version

    def _on_task_change(self, kind: str, event: Dict[str, Any]) -> None:
        self._bump()
        self._append_audit(kind, task=event["task"])

    def _write_audit_event(self, event: Mapping[str, Any]) -> None:
        self._audit.append(event)
        if self._audit_path is not None:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")

    def _flush_coalesced_audit(self) -> None:
        if self._coalesced_audit_count <= 0:
            return
        self._write_audit_event({
            "gate_version": self._version,
            "kind": "AUDIT_COALESCED",
            "ts": self._clock(),
            "original_kind": "CAPSULE_RENDERED",
            "suppressed_count": self._coalesced_audit_count,
            "fingerprint": self._last_coalescible_audit_fingerprint,
        })
        self._coalesced_audit_count = 0

    def flush_audit(self) -> None:
        """Persist any pending coalesced audit summary at a lifecycle boundary."""

        self._flush_coalesced_audit()

    def close(self) -> None:
        """Finish Gate-local persistence without changing control state."""

        self.flush_audit()

    def _append_audit(self, kind: str, **payload: Any) -> None:
        event = {"gate_version": self._version, "kind": kind, "ts": self._clock(), **payload}
        fingerprint = None
        capsule = payload.get("capsule")
        if (
            kind == "CAPSULE_RENDERED"
            and isinstance(capsule, Mapping)
            and not capsule.get("included_evidence_ids")
            and not capsule.get("stale")
        ):
            fingerprint = stable_fingerprint(
                self._version,
                capsule.get("agent_role"),
                capsule.get("phase"),
                capsule.get("direction"),
                capsule.get("recipient_id"),
                capsule.get("delivery_mode"),
                capsule.get("excluded_reason"),
                capsule.get("token_estimate"),
            )
        if fingerprint and fingerprint == self._last_coalescible_audit_fingerprint:
            self._coalesced_audit_count += 1
            return
        self._flush_coalesced_audit()
        self._write_audit_event(event)
        self._last_coalescible_audit_fingerprint = fingerprint

    def _new_record(
        self,
        *,
        type: str,
        content: str,
        thread_id: int,
        delegation_id: Optional[int],
        evidence: tuple[str, ...],
        branch_id: Optional[str],
        repo_revision: Optional[str],
        artifact_fingerprint: Optional[str],
        version: int,
        key: str,
        task_instruction: Optional[str],
        evidence_scope: tuple[str, ...],
        source: str,
        audience: tuple[str, ...],
        portable_across_revisions: bool,
        producer_role: str,
        message_kind: str,
        visibility: str,
        priority: int,
    ) -> MemoryRecord:
        self._sequence += 1
        gate_version = self._bump()
        now = self._clock()
        return MemoryRecord(
            record_id=f"{self.task_id}:{self._sequence}",
            sequence=self._sequence,
            gate_version=gate_version,
            key=key,
            type=type,
            content=content,
            normalized_content=_normalize(content),
            thread_id=int(thread_id),
            delegation_id=int(delegation_id) if delegation_id is not None else None,
            status=MemoryStatus.ACTIVE,
            version=version,
            evidence_refs=evidence,
            branch_id=str(branch_id) if branch_id is not None else None,
            repo_revision=str(repo_revision) if repo_revision is not None else None,
            artifact_fingerprint=(
                str(artifact_fingerprint)
                if artifact_fingerprint is not None else None
            ),
            task_instruction=task_instruction,
            evidence_scope=evidence_scope,
            source=source,
            audience=audience,
            portable_across_revisions=portable_across_revisions,
            producer_role=producer_role,
            message_kind=message_kind,
            visibility=visibility,
            priority=priority,
            created_at=now,
            updated_at=now,
        )

    @staticmethod
    def _derive_key(type: str, content: str, explicit: Optional[Any]) -> str:
        if explicit is not None and str(explicit).strip():
            return str(explicit).strip().lower()
        if type == "PATCH_SUMMARY":
            for part in content.split("|"):
                if part.strip().lower().startswith("files="):
                    return f"patch:{_normalize(part.split('=', 1)[1])}"
        relation = _RELATION_RE.match(content)
        if relation:
            return f"{type.lower()}:{_normalize(relation.group('subject'))}"
        paths = sorted(set(_PATH_RE.findall(content)))
        if paths:
            return f"{type.lower()}:{'|'.join(paths[:3])}:{_normalize(content)}"
        return f"{type.lower()}:{_normalize(content)}"

    @staticmethod
    def _conflict_scope(
        *,
        type_name: str,
        branch_id: Optional[str],
        repo_revision: Optional[str],
        visibility: str,
        message_kind: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Compare shared claims globally without discarding branch provenance."""
        shared_claim = (
            visibility == "cross_branch"
            and type_name in {"FACT", "OBSERVED"}
            and message_kind != "verification"
        )
        return (
            None if shared_claim else (str(branch_id) if branch_id is not None else None),
            str(repo_revision) if repo_revision is not None else None,
        )

    async def propose(
        self,
        thread_id: int = 0,
        type: str = "",
        content: str = "",
        *,
        evidence: Any = None,
        evidence_refs: Any = None,
        branch_id: Optional[str] = None,
        repo_revision: Optional[str] = None,
        artifact_fingerprint: Optional[str] = None,
        version: Optional[int] = None,
        advance_version: bool = False,
        key: Optional[str] = None,
        memory_key: Optional[str] = None,
        fact_key: Optional[str] = None,
        subject: Optional[str] = None,
        delegation_id: Optional[int] = None,
        ttl_seconds: Optional[float] = None,
        task_instruction: Optional[str] = None,
        evidence_scope: Any = None,
        scope: Any = None,
        source: str = "agent_note",
        audience: Any = None,
        portable_across_revisions: Optional[bool] = None,
        producer_role: str = "unknown",
        message_kind: str = "memory",
        visibility: str = "cross_branch",
        priority: int = 0,
        **_: Any,
    ) -> MemoryRecord:
        """Validate and publish one candidate record.

        Ordering is deliberate: missing evidence, staleness and conflict are
        decided before exact dedupe. A higher record version supersedes lower
        versions; competing contents at the same version become disputed.
        """
        type_name = str(type).strip().upper()
        text = str(content or "").strip()
        if type_name not in VALID_TYPES:
            raise ValueError(f"invalid type {type!r}; must be one of {VALID_TYPES}")
        if not text:
            raise ValueError("content is empty after strip()")
        refs = _evidence_refs(evidence_refs if evidence_refs is not None else evidence)
        scopes = _scope_refs(evidence_scope if evidence_scope is not None else scope)
        audience_values = (audience,) if isinstance(audience, str) else (audience or ())
        audiences = tuple(dict.fromkeys(
            str(item).strip().lower()
            for item in audience_values
            if str(item).strip()
        ))
        portable = (
            type_name == "PATCH_SUMMARY"
            if portable_across_revisions is None
            else bool(portable_across_revisions)
        )
        visibility_name = str(visibility or "cross_branch").strip().lower()
        if visibility_name not in {"branch", "cross_branch"}:
            raise ValueError("visibility must be 'branch' or 'cross_branch'")
        if type_name == "PATCH_SUMMARY" and not refs:
            refs = _patch_evidence(text)
        record_key = self._derive_key(
            type_name, text, key or memory_key or fact_key or subject
        )
        scope = self._conflict_scope(
            type_name=type_name,
            branch_id=branch_id,
            repo_revision=repo_revision,
            visibility=visibility_name,
            message_kind=str(message_kind or "memory").strip().lower(),
        )

        async with self._lock:
            live = [
                record for record in self._records
                if record.key == record_key
                and self._conflict_scope(
                    type_name=record.type,
                    branch_id=record.branch_id,
                    repo_revision=record.repo_revision,
                    visibility=record.visibility,
                    message_kind=record.message_kind,
                ) == scope
                and record.status in (MemoryStatus.ACTIVE, MemoryStatus.DISPUTED)
            ]
            latest_version = max((record.version for record in live), default=1)
            if advance_version:
                record_version = max((record.version for record in live), default=0) + 1
            else:
                record_version = int(version) if version is not None else latest_version
            record = self._new_record(
                type=type_name,
                content=text,
                thread_id=thread_id,
                delegation_id=delegation_id,
                evidence=refs,
                branch_id=branch_id,
                repo_revision=repo_revision,
                artifact_fingerprint=artifact_fingerprint,
                version=record_version,
                key=record_key,
                task_instruction=task_instruction,
                evidence_scope=scopes,
                source=str(source or "agent_note"),
                audience=audiences,
                portable_across_revisions=portable,
                producer_role=str(producer_role or "unknown").strip().lower(),
                message_kind=str(message_kind or "memory").strip().lower(),
                visibility=visibility_name,
                priority=int(priority),
            )

            if self._is_official_evaluation(record):
                record.status = MemoryStatus.REJECTED
                record.rejection_reason = "official evaluation is benchmark-private"
                self._records.append(record)
                self._append_audit("OFFICIAL_EVALUATION_REJECTED", record=record.to_dict())
                return record

            if self.require_evidence and type_name in _EVIDENCE_REQUIRED and not refs:
                record.status = MemoryStatus.REJECTED
                record.rejection_reason = "missing evidence"
                self._records.append(record)
                self._append_audit("REJECTED", record=record.to_dict())
                return record

            if live and record_version < latest_version:
                record.status = MemoryStatus.REJECTED
                record.rejection_reason = f"stale version {record_version} < {latest_version}"
                self._records.append(record)
                self._append_audit("STALE_REJECTED", record=record.to_dict())
                return record

            same_version = [item for item in live if item.version == record_version]
            conflicts = [
                item for item in same_version
                if item.normalized_content != record.normalized_content
            ]
            if conflicts:
                for item in conflicts:
                    item.status = MemoryStatus.DISPUTED
                    item.updated_at = self._clock()
                    if record.record_id not in item.conflict_with:
                        item.conflict_with += (record.record_id,)
                record.status = MemoryStatus.DISPUTED
                record.conflict_with = tuple(item.record_id for item in conflicts)
                self._records.append(record)
                self._append_audit("CONFLICT", record=record.to_dict())
                return record

            duplicate = next(
                (item for item in same_version if item.normalized_content == record.normalized_content),
                None,
            )
            if duplicate is not None:
                duplicate.duplicate_count += 1
                duplicate.updated_at = self._clock()
                self._append_audit(
                    "DEDUPED", record_id=duplicate.record_id,
                    duplicate_count=duplicate.duplicate_count,
                )
                return duplicate

            backing_entry = await self.shared_lessons.note(
                thread_id=int(thread_id),
                type=type_name,
                content=text,
                delegation_id=delegation_id,
                ttl_seconds=ttl_seconds,
                task_instruction=task_instruction,
            )
            if backing_entry is None:
                record.status = MemoryStatus.REJECTED
                record.rejection_reason = "backing store suppressed record"
                self._records.append(record)
                self._append_audit("BACKING_REJECTED", record=record.to_dict())
                return record

            superseded = [item for item in live if item.version < record_version]
            for item in superseded:
                item.status = MemoryStatus.SUPERSEDED
                item.updated_at = self._clock()
            record.supersedes = tuple(item.record_id for item in superseded)
            record.backing_entry = dict(backing_entry)
            self._records.append(record)
            if record.branch_id is not None and record.repo_revision is not None:
                self._branch_revisions[record.branch_id] = record.repo_revision
            self._append_audit("ACCEPTED", record=record.to_dict())
            return record

    @staticmethod
    def _proposal_scope(plan: Mapping[str, Any], params: Mapping[str, Any]) -> tuple[str, ...]:
        values: List[Any] = []
        for source in (plan, params):
            for key in ("scope", "affected_scope", "evidence_scope"):
                value = source.get(key)
                if isinstance(value, str):
                    values.append(value)
                elif value:
                    values.extend(value)
        if not values:
            for key in ("expected_evidence", "success_criteria"):
                value = plan.get(key) or ()
                if isinstance(value, str):
                    values.append(f"{key}:{value}")
                else:
                    values.extend(f"{key}:{item}" for item in value if str(item))
        return tuple(str(item) for item in values if str(item or "").strip())

    async def preflight_action(
        self,
        *,
        branch_id: str,
        action: str,
        params: Optional[Mapping[str, Any]] = None,
        plan: Optional[Mapping[str, Any]] = None,
        repo_revision: Optional[str] = None,
        artifact_fingerprint: Optional[str] = None,
        evidence_ids: Iterable[str] = (),
        validation_failure_ids: Iterable[str] = (),
        requirements_remaining: Iterable[str] = (),
        patch_state: str = "unknown",
        patch_valid: bool = True,
        budget_remaining: Optional[int] = None,
        worker_steps_used: int = 0,
        worker_step_limit: int = 15,
    ) -> ControlDirective:
        """Return a serialized Gate authorization for a semantic proposal."""

        params = dict(params or {})
        plan = dict(plan or {})
        intent = str(
            params.get("task_instruction")
            or plan.get("objective")
            or params.get("reason")
            or action
        )
        revision = repo_revision or self.latest_repo_revision(branch_id)
        proposal = ControlProposal(
            branch_id=str(branch_id),
            action=str(action),
            intent=intent,
            scope=self._proposal_scope(plan, params),
            repo_revision=revision,
            artifact_fingerprint=artifact_fingerprint or revision,
            evidence_ids=tuple(str(item) for item in evidence_ids if str(item)),
            validation_failure_ids=tuple(
                str(item) for item in validation_failure_ids if str(item)
            ),
            requirements_remaining=tuple(
                str(item) for item in requirements_remaining if str(item)
            ),
            patch_state=str(patch_state or "unknown"),
            patch_valid=bool(patch_valid),
            budget_remaining=budget_remaining,
            worker_steps_used=max(0, int(worker_steps_used)),
            worker_step_limit=max(1, int(worker_step_limit)),
        )
        async with self._lock:
            directive = self._control.preflight(proposal)
            self._append_audit(
                "CONTROL_PREFLIGHT",
                proposal={
                    "branch_id": proposal.branch_id,
                    "action": proposal.action,
                    "intent_fingerprint": proposal.intent_fingerprint,
                    "scope": list(proposal.normalized_scope),
                    "repo_revision": proposal.repo_revision,
                    "artifact_fingerprint": proposal.artifact_fingerprint,
                },
                directive=directive.to_dict(),
            )
            return directive

    async def observe_control_result(
        self,
        *,
        branch_id: str,
        action: str,
        params: Optional[Mapping[str, Any]] = None,
        plan: Optional[Mapping[str, Any]] = None,
        result: Optional[Mapping[str, Any]] = None,
        directive: Optional[ControlDirective | Mapping[str, Any]] = None,
        budget_remaining: Optional[int] = None,
        worker_step_limit: int = 15,
        worker_steps_used: Optional[int] = None,
        continuation_chunks_used: int = 0,
        continuation_chunk_limit: int = 0,
    ) -> ControlDirective:
        """Reduce structured execution evidence into the next Gate directive."""

        result = dict(result or {})
        execution = dict(result.get("execution_evidence") or {})
        finish = dict(result.get("finish_result") or {})
        revision = str(
            execution.get("repo_revision")
            or execution.get("artifact_fingerprint")
            or self.latest_repo_revision(branch_id)
            or ""
        ) or None
        quality = ExecutionQuality.from_execution(execution)
        progress = _execution_progress_markers(quality)
        evidence_ids = self.evidence_ids(branch_id, revision)
        remaining_requirements = quality.requirements_remaining
        completed = bool(
            str(finish.get("status", "")).lower() == "done"
            and not (finish.get("issues") or [])
            and quality.ready
        )
        failure_type = str(execution.get("failure_type") or "").strip().upper()
        blocked = bool(
            result.get("error")
            or failure_type in {
                "PATCH_INVALID", "BUILD_FAIL", "STATIC_CHECK_FAIL",
            }
        )
        proposal = ControlProposal(
            branch_id=str(branch_id),
            action=str(action),
            intent=str(
                (params or {}).get("task_instruction")
                or (plan or {}).get("objective")
                or action
            ),
            scope=self._proposal_scope(dict(plan or {}), dict(params or {})),
            repo_revision=revision,
            artifact_fingerprint=str(
                execution.get("artifact_fingerprint") or revision or ""
            ) or None,
            evidence_ids=tuple(evidence_ids),
            validation_failure_ids=quality.failed_checks,
            requirements_remaining=remaining_requirements,
            patch_state=str(execution.get("patch_state") or "unknown"),
            patch_valid=bool(execution.get("patch_valid", True)),
            budget_remaining=budget_remaining,
            worker_steps_used=max(
                0,
                int(
                    result.get("steps_taken", 0)
                    if worker_steps_used is None
                    else worker_steps_used
                ),
            ),
            worker_step_limit=max(1, int(worker_step_limit)),
            progress_markers=progress,
            quality=quality,
            continuation_chunks_used=max(0, int(continuation_chunks_used)),
            continuation_chunk_limit=max(0, int(continuation_chunk_limit)),
            blocked=blocked,
            completed=completed,
        )
        intent_id = None
        if isinstance(directive, ControlDirective):
            intent_id = directive.blocking_intent_id
        elif isinstance(directive, Mapping):
            intent_id = directive.get("blocking_intent_id")
        async with self._lock:
            next_directive = self._control.observe_result(
                proposal,
                intent_id=str(intent_id) if intent_id else None,
            )
            self._append_audit(
                "CONTROL_RESULT",
                proposal={
                    "branch_id": proposal.branch_id,
                    "action": proposal.action,
                    "intent_fingerprint": proposal.intent_fingerprint,
                    "completed": proposal.completed,
                    "blocked": proposal.blocked,
                    "progress_markers": list(proposal.progress_markers[:12]),
                    "quality": {
                        "relation": next_directive.quality_relation,
                        "near_miss": quality.near_miss,
                        "ready": quality.ready,
                        "unresolved": list(quality.unresolved[:12]),
                    },
                    "continuation_chunks_used": (
                        proposal.continuation_chunks_used
                    ),
                    "continuation_chunk_limit": (
                        proposal.continuation_chunk_limit
                    ),
                },
                directive=next_directive.to_dict(),
            )
            return next_directive

    def render_control_directive(self, branch_id: str) -> str:
        directive = self._control.current_directive(str(branch_id))
        return directive.render() if directive is not None else ""

    async def note(
        self,
        thread_id: int,
        type: str,
        content: str,
        delegation_id: Optional[int] = None,
        ttl_seconds: Optional[float] = None,
        task_instruction: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        record = await self.propose(
            thread_id=thread_id,
            type=type,
            content=content,
            delegation_id=delegation_id,
            ttl_seconds=ttl_seconds,
            task_instruction=task_instruction,
            **kwargs,
        )
        return record.to_entry() if record.status == MemoryStatus.ACTIVE else None

    @staticmethod
    def _role_types(role: str) -> set[str]:
        role = str(role or "planner").lower()
        if role in ("verifier", "reviewer", "regulator", "planregulator", "summarizer"):
            return {"FACT", "OBSERVED", "FAIL", "PATCH_SUMMARY"}
        if role in ("implementer", "worker", "executor"):
            return {"FACT", "TRIED", "OBSERVED", "FAIL", "CLAIM", "PATCH_SUMMARY"}
        return set(VALID_TYPES)

    @classmethod
    def _phase_types(cls, role: str, phase: Optional[str]) -> set[str]:
        phase_name = str(phase or "").strip().lower()
        if phase_name in ("review", "validate", "verification", "finalize"):
            return {"FACT", "OBSERVED", "FAIL", "PATCH_SUMMARY"}
        if phase_name in ("execute", "implementation"):
            return {"FACT", "TRIED", "OBSERVED", "FAIL", "CLAIM", "PATCH_SUMMARY"}
        return cls._role_types(role)

    @staticmethod
    def _is_official_evaluation(record: MemoryRecord) -> bool:
        key = _normalize(record.key).replace("-", "_")
        content = _normalize(record.content)
        source = _normalize(record.source).replace("-", "_")
        producer = _normalize(record.producer_role).replace("-", "_")
        message_kind = _normalize(record.message_kind).replace("-", "_")
        structured = (
            source in {"grader", "official_evaluation", "official_grader", "submit_tool"}
            or producer in {"evaluator", "grader", "official_grader"}
            or message_kind in {
                "grader_result",
                "official_evaluation",
                "official_grade",
                "submission_result",
            }
            or any(
                _normalize(ref).startswith(("grader:", "official_grader:"))
                for ref in record.evidence_refs
            )
        )
        return (
            structured
            or key in {"reward", "official_reward", "official reward"}
            or key.startswith("official_reward:")
            or "official reward" in content
            or "official evaluation reward" in content
            or re.search(r"\bofficial[_ ]?reward\s*[=:]", content) is not None
            or re.search(
                r"\bofficial[_ ]+evaluation[_ ]+reward\s*[=:]",
                content,
            ) is not None
        )

    def _select_with_metadata(
        self,
        *,
        role: str,
        phase: Optional[str],
        branch_id: Optional[str],
        repo_revision: Optional[str],
        current_task: Optional[str],
        window_tokens: int,
        allowed_types: Optional[Iterable[str]] = None,
        excluded_sequences: Iterable[int] = (),
        require_evidence_refs: bool = False,
    ) -> tuple[List[MemoryRecord], Counter]:
        types = (
            {str(item).upper() for item in allowed_types}
            if allowed_types
            else self._phase_types(role, phase)
        )
        direction = str(branch_id) if branch_id is not None else None
        revision = str(repo_revision) if repo_revision is not None else None
        excluded: Counter = Counter()
        delivered = set(excluded_sequences)
        records: List[MemoryRecord] = []
        verified_cross_branch_types = {"FACT", "OBSERVED", "FAIL", "PATCH_SUMMARY"}

        for record in self._records:
            if record.status != MemoryStatus.ACTIVE:
                excluded[f"status:{record.status.value.lower()}"] += 1
                continue
            if self._is_official_evaluation(record):
                excluded["official_evaluation"] += 1
                continue
            if record.type not in types:
                excluded["role_or_phase"] += 1
                continue
            if require_evidence_refs and not record.evidence_refs:
                excluded["missing_evidence"] += 1
                continue
            if record.audience and role not in record.audience:
                excluded["audience"] += 1
                continue
            if (
                revision is not None
                and record.repo_revision not in (None, revision)
                and not record.portable_across_revisions
            ):
                excluded["stale_revision"] += 1
                continue
            if direction is not None and record.branch_id not in (None, direction):
                safely_shared = (
                    record.visibility == "cross_branch"
                    and
                    record.type in verified_cross_branch_types
                    and bool(record.evidence_refs)
                    and (
                        record.repo_revision in (None, revision)
                        or record.portable_across_revisions
                    )
                )
                if not safely_shared:
                    excluded["other_branch_unverified"] += 1
                    continue
            if record.sequence in delivered:
                excluded["already_delivered"] += 1
                continue
            records.append(record)

        current = _normalize(current_task)
        priority = {"PATCH_SUMMARY": 0, "FAIL": 1, "FACT": 2, "OBSERVED": 3, "CLAIM": 4, "TRIED": 5}

        def evidence_rank(record: MemoryRecord) -> int:
            if record.type in {"FACT", "OBSERVED", "PATCH_SUMMARY"} and record.evidence_refs:
                return 0
            if record.source == "gate_observation" and record.evidence_refs:
                return 1
            if record.evidence_refs:
                return 2
            return 3

        records.sort(key=lambda record: (
            0 if current and current in _normalize(record.task_instruction or record.content) else 1,
            0 if record.message_kind == "plan_handoff" else 1,
            evidence_rank(record),
            -record.priority,
            priority.get(record.type, 9),
            -record.version,
            -record.sequence,
        ))
        budget = max(
            0,
            max(0, int(window_tokens)) * 4 - len("[Gate context]\n"),
        )
        kept: List[MemoryRecord] = []
        used = 0
        for record in records:
            size = len(self._format_record(record)) + 1
            if used + size > budget:
                excluded["token_budget"] += 1
                continue
            used += size
            kept.append(record)
        return kept, excluded

    def _select(
        self,
        *,
        role: str,
        branch_id: Optional[str],
        repo_revision: Optional[str],
        current_task: Optional[str],
        window_tokens: int,
        allowed_types: Optional[Iterable[str]] = None,
    ) -> List[MemoryRecord]:
        records, _ = self._select_with_metadata(
            role=role,
            phase=None,
            branch_id=branch_id,
            repo_revision=repo_revision,
            current_task=current_task,
            window_tokens=window_tokens,
            allowed_types=allowed_types,
        )
        return records

    async def _select_delivery_records(
        self,
        *,
        role: str,
        phase: str,
        branch_id: Optional[str],
        repo_revision: Optional[str],
        current_task: Optional[str],
        window_tokens: int,
        allowed_types: Optional[Sequence[str]],
        excluded_sequences: Iterable[int],
    ) -> tuple[List[MemoryRecord], Counter]:
        """Select records for one capsule after deterministic eligibility checks.

        ``GateAgent`` overrides this policy hook with semantic LLM selection.
        The base Gate preserves the original deterministic behavior.
        """

        return self._select_with_metadata(
            role=role,
            phase=phase,
            branch_id=branch_id,
            repo_revision=repo_revision,
            current_task=current_task,
            window_tokens=window_tokens,
            allowed_types=allowed_types,
            excluded_sequences=excluded_sequences,
        )

    @staticmethod
    def _checkpoint_parts(
        checkpoint: Any,
    ) -> tuple[Optional[str], Optional[int], Optional[str]]:
        if checkpoint is None:
            return None, None, None
        if isinstance(checkpoint, Mapping):
            checkpoint_id = checkpoint.get("checkpoint_id", checkpoint.get("id"))
            gate_version = checkpoint.get("gate_version")
            repo_revision = checkpoint.get("repo_revision", checkpoint.get("repo_digest"))
        else:
            checkpoint_id = getattr(checkpoint, "checkpoint_id", checkpoint)
            gate_version = getattr(checkpoint, "gate_version", None)
            repo_revision = getattr(checkpoint, "repo_revision", None)
        try:
            parsed_version = int(gate_version) if gate_version is not None else None
        except (TypeError, ValueError):
            parsed_version = None
        return (
            str(checkpoint_id).strip() if checkpoint_id is not None else None,
            parsed_version,
            str(repo_revision).strip() if repo_revision is not None else None,
        )

    def _record_capsule(
        self,
        *,
        role: str,
        phase: str,
        direction: Optional[str],
        checkpoint_id: Optional[str],
        records: Sequence[MemoryRecord],
        excluded: Counter,
        rendered: str,
        stale: bool,
        recipient_id: Optional[str] = None,
        delivery_mode: str = "snapshot",
        delivered_through_sequence: int = 0,
    ) -> None:
        self._capsule_sequence += 1
        included = []
        for record in records:
            included.append(record.record_id)
            included.extend(record.evidence_refs)
        metadata = GateCapsuleMetadata(
            capsule_id=f"{self.task_id}:capsule:{self._capsule_sequence}",
            agent_role=role,
            phase=phase,
            direction=direction,
            checkpoint_id=checkpoint_id,
            gate_version=self.version,
            included_evidence_ids=tuple(dict.fromkeys(included)),
            excluded_reason=tuple(sorted((str(key), int(value)) for key, value in excluded.items())),
            token_estimate=(len(rendered) + 3) // 4,
            stale=stale,
            recipient_id=recipient_id,
            delivery_mode=delivery_mode,
            delivered_through_sequence=delivered_through_sequence,
        )
        self._capsules.append(metadata)
        self._append_audit("CAPSULE_RENDERED", capsule=metadata.to_dict())

    @staticmethod
    def _format_record(record: MemoryRecord) -> str:
        fields = [record.type]
        if record.branch_id is not None:
            fields.append(f"branch={record.branch_id}")
        if record.producer_role != "unknown":
            fields.append(f"from={record.producer_role}")
        if record.message_kind != "memory":
            fields.append(f"kind={record.message_kind}")
        evidence = (
            f" evidence_ids={json.dumps(list(record.evidence_refs), ensure_ascii=False)}"
            if record.evidence_refs else ""
        )
        return f"- {' '.join(fields)}: {record.content}{evidence}"

    async def render_for(
        self,
        role: str = "planner",
        thread_id: Optional[int] = None,
        branch_id: Optional[str] = None,
        current_task: Optional[str] = None,
        window_tokens: int = 500,
        repo_revision: Optional[str] = None,
        *,
        allowed_types: Optional[Sequence[str]] = None,
        include_tasks: bool = True,
        agent_role: Optional[str] = None,
        phase: Optional[str] = None,
        direction: Optional[str] = None,
        checkpoint: Any = None,
        recipient_id: Optional[str] = None,
        delivery_mode: str = "snapshot",
    ) -> str:
        # New callers may use the concise positional form
        # render_for(agent_role, phase, direction, checkpoint). Existing callers
        # pass an integer thread_id in the second position and are unchanged.
        known_phases = {
            "propose", "review", "select", "execute", "implementation",
            "validate", "verification", "commit", "finalize",
        }
        if (
            agent_role is None
            and phase is None
            and isinstance(thread_id, str)
            and thread_id.strip().lower() in known_phases
        ):
            agent_role = role
            phase = thread_id
            direction = branch_id
            checkpoint = current_task if checkpoint is None else checkpoint
            thread_id = None
            branch_id = None
            current_task = None
        del thread_id  # reserved for future self-exclusion policy
        role = str(agent_role or role or "planner").strip().lower()
        phase_name = str(phase or "unspecified").strip().lower()
        delivery_mode = str(delivery_mode or "snapshot").strip().lower()
        branch_id = direction if direction is not None else branch_id
        checkpoint_id, checkpoint_version, checkpoint_revision = self._checkpoint_parts(checkpoint)
        repo_revision = (
            repo_revision
            or checkpoint_revision
            or self.latest_repo_revision(branch_id)
        )
        stale = checkpoint_version is not None and checkpoint_version != self.version
        executable_phase = phase_name in {
            "execute", "implementation", "validate", "verification", "commit", "finalize"
        }
        if stale and executable_phase:
            excluded = Counter({"stale_checkpoint": 1})
            rendered = "(stale gated capsule; refresh from the current checkpoint)"
            self._record_capsule(
                role=role,
                phase=phase_name,
                direction=str(branch_id) if branch_id is not None else None,
                checkpoint_id=checkpoint_id,
                records=(),
                excluded=excluded,
                rendered=rendered,
                stale=True,
                recipient_id=recipient_id,
                delivery_mode=delivery_mode,
            )
            return rendered

        cursor_key = None
        delivered: set[int] = set()
        if recipient_id and delivery_mode == "delta":
            cursor_key = (str(branch_id or "global"), role, str(recipient_id))
            delivered = self._delivery_receipts.setdefault(cursor_key, set())

        sticky_records: List[MemoryRecord] = []
        delta_window = max(0, int(window_tokens))
        if cursor_key is not None and delta_window:
            high_signal_types = {"FACT", "OBSERVED", "FAIL", "PATCH_SUMMARY"}
            sticky_types = (
                tuple(sorted(high_signal_types.intersection(
                    str(item).upper() for item in allowed_types
                )))
                if allowed_types is not None
                else tuple(sorted(high_signal_types))
            )
            sticky_window = min(256, delta_window // 4)
            if sticky_types and sticky_window:
                sticky_records, _ = self._select_with_metadata(
                    role=role,
                    phase=phase_name,
                    branch_id=branch_id,
                    repo_revision=repo_revision,
                    current_task=current_task,
                    window_tokens=sticky_window,
                    allowed_types=sticky_types,
                    require_evidence_refs=True,
                )
                sticky_records = [
                    record
                    for record in sticky_records
                    if record.type == "PATCH_SUMMARY" or record.priority >= 2
                ][:_MAX_STICKY_EVIDENCE_RECORDS]
                sticky_cost = sum(
                    (len(self._format_record(record)) + 4) // 4
                    for record in sticky_records
                )
                delta_window = max(0, delta_window - sticky_cost)

        delta_records, excluded = await self._select_delivery_records(
            role=role,
            phase=phase_name,
            branch_id=branch_id,
            repo_revision=repo_revision,
            current_task=current_task,
            window_tokens=delta_window,
            allowed_types=allowed_types,
            excluded_sequences=delivered,
        )
        records_by_sequence = {
            record.sequence: record
            for record in (*sticky_records, *delta_records)
        }
        records = list(records_by_sequence.values())
        delivered_through = 0
        if cursor_key is not None:
            if records:
                delivered.update(record.sequence for record in records)
                delivered_through = max(record.sequence for record in records)
                self._delivery_cursors[cursor_key] = max(
                    delivered_through,
                    self._delivery_cursors.get(cursor_key, 0),
                )
        parts: List[str] = []
        if include_tasks:
            task_block = self.task_ledger.render(current_task=current_task, branch_id=branch_id)
            task_event_count = len(self.task_ledger.events)
            task_already_delivered = (
                cursor_key is not None
                and self._delivery_task_events.get(cursor_key) == task_event_count
            )
            if task_block and not task_already_delivered:
                parts.append(task_block)
                if cursor_key is not None:
                    self._delivery_task_events[cursor_key] = task_event_count
        if records:
            parts.append("[Gate context]")
            parts.extend(self._format_record(record) for record in records)
        empty = "(no new gated context)" if delivery_mode == "delta" else "(no gated context yet)"
        rendered = "\n".join(parts) if parts else empty
        self._record_capsule(
            role=role,
            phase=phase_name,
            direction=str(branch_id) if branch_id is not None else None,
            checkpoint_id=checkpoint_id,
            records=records,
            excluded=excluded,
            rendered=rendered,
            stale=stale,
            recipient_id=recipient_id,
            delivery_mode=delivery_mode,
            delivered_through_sequence=delivered_through,
        )
        return rendered

    async def render(
        self,
        window_tokens: int = 500,
        viewer_thread_id: Optional[int] = None,
        viewer_delegation_id: Optional[int] = None,
        self_policy: str = "include",
        **kwargs: Any,
    ) -> str:
        del viewer_delegation_id, self_policy
        return await self.render_for(
            "planner", viewer_thread_id, kwargs.pop("branch_id", None),
            kwargs.pop("current_task", None), window_tokens,
            repo_revision=kwargs.pop("repo_revision", None),
            agent_role=kwargs.pop("agent_role", None),
            phase=kwargs.pop("phase", None),
            direction=kwargs.pop("direction", None),
            checkpoint=kwargs.pop("checkpoint", None),
        )

    async def render_peer_digest(
        self,
        window_tokens: int = 500,
        viewer_thread_id: Optional[int] = None,
        allowed_types: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> str:
        return await self.render_for(
            "implementer", viewer_thread_id, kwargs.pop("branch_id", None),
            kwargs.pop("current_task", None), window_tokens,
            repo_revision=kwargs.pop("repo_revision", None),
            allowed_types=allowed_types,
            include_tasks=False,
        )

    async def render_patch_selective_unfold(self, **kwargs: Any) -> str:
        return await self.render_for(
            "planner", kwargs.pop("thread_id", None), kwargs.pop("branch_id", None),
            kwargs.pop("current_task", None), kwargs.pop("window_tokens", 500),
            repo_revision=kwargs.pop("repo_revision", None),
            allowed_types=("PATCH_SUMMARY", "FAIL"),
            include_tasks=False,
            phase=kwargs.pop("phase", None),
            direction=kwargs.pop("direction", None),
            checkpoint=kwargs.pop("checkpoint", None),
        )

    async def read_all(self) -> List[Dict[str, Any]]:
        return [record.to_entry() for record in self._records if record.status == MemoryStatus.ACTIVE]

    async def read(self, window_tokens: int = 500, **kwargs: Any) -> List[Dict[str, Any]]:
        records = self._select(
            role=kwargs.pop("role", "planner"),
            branch_id=kwargs.pop("branch_id", None),
            repo_revision=kwargs.pop("repo_revision", None),
            current_task=kwargs.pop("current_task", None),
            window_tokens=window_tokens,
        )
        return [record.to_entry() for record in records]

    async def read_with_stats(self, window_tokens: int = 500, **kwargs: Any):
        entries = await self.read(window_tokens=window_tokens, **kwargs)
        stats = await self.get_stats(window_tokens=window_tokens)
        return entries, stats

    def format_for_prompt(self, entries: List[Dict[str, Any]]) -> str:
        if not entries:
            return "(no gated context yet)"
        return "\n".join(
            f"[t{entry.get('thread_id')}/{entry.get('type')}] {entry.get('content', '')}"
            for entry in entries
        )

    async def render_with_stats(self, window_tokens: int = 500, **kwargs: Any):
        rendered = await self.render(window_tokens=window_tokens, **kwargs)
        stats = await self.get_stats(window_tokens=window_tokens)
        stats = dict(stats)
        stats["rendered_chars_actual"] = len(rendered)
        return rendered, stats

    async def get_stats(self, window_tokens: Optional[int] = None) -> Dict[str, Any]:
        try:
            base = dict(await self.shared_lessons.get_stats(window_tokens=window_tokens))
        except Exception:
            base = {"task_id": self.task_id}
        statuses = Counter(record.status.value for record in self._records)
        base.update({
            "gate_version": self.version,
            "gate": {
                "records": len(self._records),
                "by_status": {status.value: statuses.get(status.value, 0) for status in MemoryStatus},
                "audit_events": len(self._audit),
                "capsules": len(self._capsules),
                "control_mode": self.control_mode,
                "control_version": self._control.state.version,
                "control_intents": len(self._control.state.intents),
            },
            "task_ledger": self.task_ledger.stats(),
        })
        return base

    def __getattr__(self, name: str) -> Any:
        return getattr(self.shared_lessons, name)


class GateAgent(ContextGate):
    """Active Gate that observes executions and semantically routes safe evidence."""

    def __init__(
        self,
        *args: Any,
        active_observation_enabled: bool = True,
        selection_mode: str = "deterministic",
        selector_llm: Any = None,
        selection_min_tokens: int = 2048,
        selection_max_tokens: int = 16384,
        selection_completion_tokens: int = 2048,
        selection_timeout_seconds: float = 120.0,
        submit_judge_enabled: bool = False,
        submit_judge_llm: Any = None,
        submit_judge_completion_tokens: int = 1024,
        submit_judge_timeout_seconds: float = 60.0,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.active_observation_enabled = bool(active_observation_enabled)
        self.selection_mode = str(selection_mode or "deterministic").strip().lower()
        if self.selection_mode not in {"deterministic", "llm"}:
            raise ValueError("selection_mode must be 'deterministic' or 'llm'")
        self._llm_selector = (
            LLMGateSelector(
                selector_llm,
                min_budget_tokens=selection_min_tokens,
                max_budget_tokens=selection_max_tokens,
                completion_tokens=selection_completion_tokens,
                timeout_seconds=selection_timeout_seconds,
            )
            if self.selection_mode == "llm" and selector_llm is not None
            else None
        )
        if self.selection_mode == "llm" and self._llm_selector is None:
            self._append_audit(
                "LLM_SELECTION_UNAVAILABLE",
                fallback="deterministic",
            )
        reviewer_llm = submit_judge_llm or selector_llm
        self._llm_submit_judge = (
            LLMSubmitJudge(
                reviewer_llm,
                completion_tokens=submit_judge_completion_tokens,
                timeout_seconds=submit_judge_timeout_seconds,
            )
            if submit_judge_enabled and reviewer_llm is not None
            else None
        )
        if submit_judge_enabled and self._llm_submit_judge is None:
            self._append_audit(
                "LLM_SUBMIT_JUDGE_UNAVAILABLE",
                fallback="verify",
            )

    async def judge_submission(
        self,
        *,
        current_task: str,
        branch_id: str,
        patch: Mapping[str, Any],
        finish_result: Mapping[str, Any],
        execution_evidence: Mapping[str, Any],
    ) -> Optional[LLMSubmitJudgment]:
        """Return an LLM judgment for automatic submission, when configured."""
        judge = self._llm_submit_judge
        if judge is None:
            return None
        judgment = await judge.judge(
            current_task=current_task,
            branch_id=branch_id,
            patch=patch,
            finish_result=finish_result,
            execution_evidence=execution_evidence,
        )
        self._append_audit(
            "LLM_SUBMIT_JUDGED",
            branch_id=str(branch_id),
            artifact_fingerprint=str(
                patch.get("artifact_fingerprint")
                or patch.get("repo_revision")
                or ""
            ) or None,
            **judgment.to_dict(),
        )
        return judgment

    async def _select_delivery_records(
        self,
        *,
        role: str,
        phase: str,
        branch_id: Optional[str],
        repo_revision: Optional[str],
        current_task: Optional[str],
        window_tokens: int,
        allowed_types: Optional[Sequence[str]],
        excluded_sequences: Iterable[int],
    ) -> tuple[List[MemoryRecord], Counter]:
        if self._llm_selector is None:
            return await super()._select_delivery_records(
                role=role,
                phase=phase,
                branch_id=branch_id,
                repo_revision=repo_revision,
                current_task=current_task,
                window_tokens=window_tokens,
                allowed_types=allowed_types,
                excluded_sequences=excluded_sequences,
            )

        # Give the LLM every deterministically eligible record, not merely the
        # prefix that the legacy priority order can fit into the final capsule.
        candidate_tokens = 1 + sum(
            (len(self._format_record(record)) + 4) // 4
            for record in self._records
        )
        candidates, excluded = self._select_with_metadata(
            role=role,
            phase=phase,
            branch_id=branch_id,
            repo_revision=repo_revision,
            current_task=current_task,
            window_tokens=max(int(window_tokens), candidate_tokens),
            allowed_types=allowed_types,
            excluded_sequences=excluded_sequences,
        )
        if not candidates or int(window_tokens) <= 0:
            return candidates, excluded

        decision = await self._llm_selector.select(
            candidates,
            current_task=current_task,
            role=role,
            phase=phase,
            branch_id=branch_id,
            repo_revision=repo_revision,
            gate_version=self.version,
            window_tokens=window_tokens,
            formatter=self._format_record,
        )
        selected = list(decision.records)
        excluded["llm_not_selected"] += max(0, len(candidates) - len(selected))
        if decision.fallback_reason:
            excluded["llm_fallback"] += 1
        self._append_audit(
            "LLM_CONTEXT_SELECTED",
            branch_id=str(branch_id) if branch_id is not None else None,
            role=role,
            phase=phase,
            repo_revision=repo_revision,
            candidate_record_ids=[record.record_id for record in candidates],
            selected_record_ids=[record.record_id for record in selected],
            budget_tokens=decision.budget_tokens,
            cache_hit=decision.cache_hit,
            fallback_reason=decision.fallback_reason,
            selection_reason=decision.selection_reason,
        )
        return selected, excluded

    async def get_stats(self, window_tokens: Optional[int] = None) -> Dict[str, Any]:
        stats = await super().get_stats(window_tokens=window_tokens)
        selector = self._llm_selector
        stats["gate"]["selection_mode"] = self.selection_mode
        stats["gate"]["llm_selection"] = {
            "enabled": selector is not None,
            "calls": selector.call_count if selector is not None else 0,
            "cache_hits": selector.cache_hits if selector is not None else 0,
            "fallbacks": selector.fallback_count if selector is not None else 0,
        }
        submit_judge = self._llm_submit_judge
        stats["gate"]["llm_submit_judge"] = {
            "enabled": submit_judge is not None,
            "calls": submit_judge.call_count if submit_judge is not None else 0,
            "cache_hits": submit_judge.cache_hits if submit_judge is not None else 0,
            "fallbacks": submit_judge.fallback_count if submit_judge is not None else 0,
        }
        return stats

    async def observe_execution(
        self,
        *,
        action: Any,
        observation: Any,
        step_info: Any = None,
        thread_id: int = 0,
        branch_id: Optional[str] = None,
        delegation_id: Optional[int] = None,
        task_instruction: Optional[str] = None,
        repo_revision: Optional[str] = None,
        artifact_fingerprint: Optional[str] = None,
        source_files: Sequence[str] = (),
    ) -> tuple[MemoryRecord, ...]:
        if not self.active_observation_enabled:
            return ()
        decision = observe_execution(
            action,
            observation,
            step_info,
            source_files=tuple(str(path) for path in source_files),
        )
        published = []
        for candidate in decision.records:
            published.append(await self.propose(
                thread_id=thread_id,
                type=candidate.type,
                content=candidate.content,
                key=candidate.key,
                advance_version=True,
                evidence=candidate.evidence,
                branch_id=branch_id,
                repo_revision=repo_revision,
                artifact_fingerprint=artifact_fingerprint or repo_revision,
                delegation_id=delegation_id,
                task_instruction=task_instruction,
                evidence_scope=candidate.evidence_scope,
                source="gate_observation",
                audience=candidate.audience,
                portable_across_revisions=candidate.portable_across_revisions,
                producer_role="worker",
                message_kind=candidate.message_kind,
                visibility=candidate.visibility,
                priority=candidate.priority,
            ))
        self._append_audit(
            "EXECUTION_OBSERVED",
            thread_id=int(thread_id),
            branch_id=str(branch_id) if branch_id is not None else None,
            action=self._action_signature(action),
            published_record_ids=[record.record_id for record in published],
            ignored_reason=decision.ignored_reason,
        )
        return tuple(published)

    @staticmethod
    def _action_signature(action: Any) -> str:
        if not isinstance(action, Mapping):
            return str(action)[:240]
        params = action.get("params")
        command = params.get("command") if isinstance(params, Mapping) else None
        return " ".join(str(command or action.get("action") or "unknown").split())[:240]
