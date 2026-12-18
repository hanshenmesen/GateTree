"""Small, dependency-free data contracts for the deterministic gate."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class MemoryStatus(str, Enum):
    ACTIVE = "ACTIVE"
    DISPUTED = "DISPUTED"
    SUPERSEDED = "SUPERSEDED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class GateCapsuleMetadata:
    """Audit record for one role/phase-specific context projection."""

    capsule_id: str
    agent_role: str
    phase: str
    direction: Optional[str]
    checkpoint_id: Optional[str]
    gate_version: int
    included_evidence_ids: Tuple[str, ...] = ()
    excluded_reason: Tuple[Tuple[str, int], ...] = ()
    token_estimate: int = 0
    stale: bool = False
    recipient_id: Optional[str] = None
    delivery_mode: str = "snapshot"
    delivered_through_sequence: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["included_evidence_ids"] = list(self.included_evidence_ids)
        data["excluded_reason"] = dict(self.excluded_reason)
        return data


@dataclass
class MemoryRecord:
    record_id: str
    sequence: int
    gate_version: int
    key: str
    type: str
    content: str
    normalized_content: str
    thread_id: int
    delegation_id: Optional[int]
    status: MemoryStatus
    version: int = 1
    evidence_refs: Tuple[str, ...] = ()
    branch_id: Optional[str] = None
    repo_revision: Optional[str] = None
    artifact_fingerprint: Optional[str] = None
    task_instruction: Optional[str] = None
    evidence_scope: Tuple[str, ...] = ()
    created_at: float = 0.0
    updated_at: float = 0.0
    supersedes: Tuple[str, ...] = ()
    conflict_with: Tuple[str, ...] = ()
    rejection_reason: Optional[str] = None
    duplicate_count: int = 1
    source: str = "agent_note"
    audience: Tuple[str, ...] = ()
    portable_across_revisions: bool = False
    producer_role: str = "unknown"
    message_kind: str = "memory"
    visibility: str = "cross_branch"
    priority: int = 0
    backing_entry: Optional[Dict[str, Any]] = field(default=None, repr=False)

    @property
    def scope(self) -> Tuple[Optional[str], Optional[str]]:
        return self.branch_id, self.repo_revision

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data.pop("backing_entry", None)
        return data

    def to_entry(self) -> Dict[str, Any]:
        entry = dict(self.backing_entry or {})
        entry.update({
            "ts": self.created_at,
            "thread_id": self.thread_id,
            "type": self.type,
            "content": self.content,
            "delegation_id": self.delegation_id,
            "gate_record_id": self.record_id,
            "gate_version": self.gate_version,
            "record_version": self.version,
            "gate_status": self.status.value,
            "evidence_refs": list(self.evidence_refs),
            "branch_id": self.branch_id,
            "repo_revision": self.repo_revision,
            "artifact_fingerprint": self.artifact_fingerprint,
            "evidence_scope": list(self.evidence_scope),
            "source": self.source,
            "audience": list(self.audience),
            "portable_across_revisions": self.portable_across_revisions,
            "producer_role": self.producer_role,
            "message_kind": self.message_kind,
            "visibility": self.visibility,
            "priority": self.priority,
        })
        return entry


class TaskState(str, Enum):
    OPEN = "OPEN"
    CLAIMED = "CLAIMED"
    RUNNING = "RUNNING"
    BLOCKED = "BLOCKED"
    VALIDATING = "VALIDATING"
    DONE = "DONE"
    INVALIDATED = "INVALIDATED"


@dataclass
class TaskRecord:
    task_id: str
    title: str
    state: TaskState = TaskState.OPEN
    dependencies: Tuple[str, ...] = ()
    branch_id: Optional[str] = None
    owner: Optional[str] = None
    lease_expires_at: Optional[float] = None
    version: int = 1
    evidence_refs: Tuple[str, ...] = ()
    reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["state"] = self.state.value
        return data
