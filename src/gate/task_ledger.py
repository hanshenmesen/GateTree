"""Deterministic shared task ledger with leases and dependencies."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Optional

from .models import TaskRecord, TaskState


class TaskLedgerError(ValueError):
    pass


_ALLOWED = {
    TaskState.OPEN: {TaskState.CLAIMED, TaskState.BLOCKED, TaskState.INVALIDATED},
    TaskState.CLAIMED: {TaskState.RUNNING, TaskState.OPEN, TaskState.BLOCKED, TaskState.INVALIDATED},
    TaskState.RUNNING: {TaskState.OPEN, TaskState.BLOCKED, TaskState.VALIDATING, TaskState.INVALIDATED},
    TaskState.BLOCKED: {TaskState.OPEN, TaskState.CLAIMED, TaskState.INVALIDATED},
    TaskState.VALIDATING: {TaskState.RUNNING, TaskState.BLOCKED, TaskState.DONE, TaskState.INVALIDATED},
    TaskState.DONE: {TaskState.INVALIDATED},
    TaskState.INVALIDATED: {TaskState.OPEN},
}


def _refs(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, dict):
        return tuple(f"{k}={value[k]}" for k in sorted(value))
    return tuple(str(item).strip() for item in value if str(item).strip())


class TaskLedger:
    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        on_change: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self._clock = clock
        self._on_change = on_change
        self._tasks: Dict[str, TaskRecord] = {}
        self._events: List[Dict[str, Any]] = []

    @property
    def events(self) -> tuple[Dict[str, Any], ...]:
        return tuple(dict(event) for event in self._events)

    def _emit(self, kind: str, task: TaskRecord) -> None:
        event = {"kind": kind, "ts": self._clock(), "task": task.to_dict()}
        self._events.append(event)
        if self._on_change:
            self._on_change(kind, event)

    def add_task(
        self,
        task_id: str,
        title: Optional[str] = None,
        dependencies: Iterable[str] = (),
        branch_id: Optional[str] = None,
        **metadata: Any,
    ) -> TaskRecord:
        task_id = str(task_id).strip()
        if not task_id:
            raise TaskLedgerError("task_id is required")
        if task_id in self._tasks:
            raise TaskLedgerError(f"task already exists: {task_id}")
        task = TaskRecord(
            task_id=task_id,
            title=(title or task_id).strip(),
            dependencies=tuple(dict.fromkeys(str(dep) for dep in dependencies)),
            branch_id=branch_id,
            metadata=dict(metadata),
        )
        self._tasks[task_id] = task
        self._emit("TASK_ADDED", task)
        return task

    def ensure(self, task_id: str, title: Optional[str] = None, **kwargs: Any) -> TaskRecord:
        task = self._tasks.get(str(task_id))
        if task is not None:
            return task
        return self.add_task(task_id, title=title, **kwargs)

    def _expire_if_needed(self, task: TaskRecord) -> None:
        if (
            task.lease_expires_at is not None
            and task.lease_expires_at <= self._clock()
            and task.state in (TaskState.CLAIMED, TaskState.RUNNING)
        ):
            task.state = TaskState.OPEN
            task.owner = None
            task.lease_expires_at = None
            task.version += 1
            task.reason = "lease expired"
            self._emit("LEASE_EXPIRED", task)

    def get(self, task_id: str) -> TaskRecord:
        try:
            task = self._tasks[str(task_id)]
        except KeyError as exc:
            raise TaskLedgerError(f"unknown task: {task_id}") from exc
        self._expire_if_needed(task)
        return task

    def _require_dependencies(self, task: TaskRecord) -> None:
        unmet = [
            dep for dep in task.dependencies
            if dep not in self._tasks or self.get(dep).state != TaskState.DONE
        ]
        if unmet:
            raise TaskLedgerError(f"unmet dependencies for {task.task_id}: {unmet}")

    def claim(self, task_id: str, owner: Any, lease_seconds: float = 300.0) -> TaskRecord:
        task = self.get(task_id)
        self._require_dependencies(task)
        owner_text = str(owner).strip()
        if not owner_text:
            raise TaskLedgerError("owner is required")
        if task.state in (TaskState.CLAIMED, TaskState.RUNNING) and task.owner != owner_text:
            raise TaskLedgerError(f"task {task_id} is leased by {task.owner}")
        if task.state not in (TaskState.OPEN, TaskState.BLOCKED, TaskState.CLAIMED):
            raise TaskLedgerError(f"cannot claim {task_id} from {task.state.value}")
        task.state = TaskState.CLAIMED
        task.owner = owner_text
        task.lease_expires_at = self._clock() + max(0.0, float(lease_seconds))
        task.version += 1
        task.reason = None
        self._emit("TASK_CLAIMED", task)
        return task

    def transition(
        self,
        task_id: str,
        state: TaskState | str,
        *,
        owner: Optional[Any] = None,
        evidence: Any = None,
        reason: Optional[str] = None,
        lease_seconds: Optional[float] = None,
        force: bool = False,
    ) -> TaskRecord:
        task = self.get(task_id)
        target = state if isinstance(state, TaskState) else TaskState(str(state).upper())
        if target == TaskState.CLAIMED:
            return self.claim(task_id, owner if owner is not None else task.owner, lease_seconds or 300.0)
        if not force and target not in _ALLOWED[task.state]:
            raise TaskLedgerError(f"invalid transition {task.state.value}->{target.value}")
        if target in (TaskState.RUNNING, TaskState.VALIDATING, TaskState.DONE):
            self._require_dependencies(task)
        if owner is not None and task.owner not in (None, str(owner)):
            raise TaskLedgerError(f"task {task_id} is owned by {task.owner}")
        task.state = target
        if owner is not None:
            task.owner = str(owner)
        if lease_seconds is not None:
            task.lease_expires_at = self._clock() + max(0.0, float(lease_seconds))
        if target in (TaskState.OPEN, TaskState.BLOCKED, TaskState.DONE, TaskState.INVALIDATED):
            task.lease_expires_at = None
            if target in (TaskState.OPEN, TaskState.DONE, TaskState.INVALIDATED):
                task.owner = None
        task.evidence_refs = _refs(evidence) or task.evidence_refs
        task.reason = reason
        task.version += 1
        self._emit("TASK_TRANSITION", task)
        return task

    def snapshot(self, branch_id: Optional[str] = None) -> List[Dict[str, Any]]:
        tasks = []
        for task in self._tasks.values():
            self._expire_if_needed(task)
            if branch_id is not None and task.branch_id not in (None, branch_id):
                continue
            tasks.append(task.to_dict())
        return sorted(tasks, key=lambda item: item["task_id"])

    def render(self, current_task: Optional[str] = None, branch_id: Optional[str] = None) -> str:
        rows = self.snapshot(branch_id=branch_id)
        if not rows:
            return ""
        current = str(current_task or "").strip().lower()
        rows.sort(key=lambda row: (0 if current and current in (row["task_id"] + " " + row["title"]).lower() else 1, row["task_id"]))
        lines = ["[Task ledger]"]
        for row in rows:
            owner = f" owner={row['owner']}" if row["owner"] else ""
            deps = f" deps={','.join(row['dependencies'])}" if row["dependencies"] else ""
            lines.append(f"[{row['state']}] {row['task_id']}: {row['title']}{owner}{deps}")
        return "\n".join(lines)

    def stats(self) -> Dict[str, Any]:
        by_state = {state.value: 0 for state in TaskState}
        for row in self.snapshot():
            by_state[row["state"]] += 1
        return {"tasks": len(self._tasks), "by_state": by_state, "events": len(self._events)}
