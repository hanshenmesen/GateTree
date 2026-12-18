"""Filesystem-backed task leases for cooperative distributed work queues.

The store uses atomic directory creation rather than process-local locks, so it
works across independent processes and ordinary shared POSIX filesystems.  It
does not know about benchmarks, models, results, or success semantics.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional


@dataclass(frozen=True)
class TaskLease:
    task_id: str
    owner: str
    token: str
    claimed_at: float
    expires_at: float


class TaskLeaseStore:
    """Small crash-recoverable claim/renew/complete store."""

    def __init__(
        self,
        root: Path | str,
        *,
        ttl_seconds: float = 900.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.root = Path(root)
        self.ttl_seconds = max(1.0, float(ttl_seconds))
        self._clock = clock
        self._leases = self.root / "leases"
        self._completed = self.root / "completed"
        self._leases.mkdir(parents=True, exist_ok=True)
        self._completed.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _key(task_id: str) -> str:
        return hashlib.sha256(str(task_id).encode("utf-8")).hexdigest()

    def _lease_dir(self, task_id: str) -> Path:
        return self._leases / f"{self._key(task_id)}.lease"

    def _completed_path(self, task_id: str) -> Path:
        return self._completed / f"{self._key(task_id)}.json"

    @staticmethod
    def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp.write_text(
            json.dumps(dict(payload), ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temp, path)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return {}
        return dict(value) if isinstance(value, Mapping) else {}

    def is_completed(self, task_id: str) -> bool:
        return self._completed_path(task_id).is_file()

    def _read_lease(self, task_id: str) -> Optional[TaskLease]:
        data = self._read_json(self._lease_dir(task_id) / "metadata.json")
        try:
            if str(data.get("task_id")) != str(task_id):
                return None
            return TaskLease(
                task_id=str(data["task_id"]),
                owner=str(data["owner"]),
                token=str(data["token"]),
                claimed_at=float(data["claimed_at"]),
                expires_at=float(data["expires_at"]),
            )
        except (KeyError, TypeError, ValueError):
            return None

    def _new_lease(self, task_id: str, owner: str) -> TaskLease:
        now = float(self._clock())
        return TaskLease(
            task_id=str(task_id),
            owner=str(owner),
            token=uuid.uuid4().hex,
            claimed_at=now,
            expires_at=now + self.ttl_seconds,
        )

    def claim(self, task_id: str, *, owner: str) -> Optional[TaskLease]:
        task_id = str(task_id)
        owner = str(owner)
        if not task_id or not owner or self.is_completed(task_id):
            return None
        lease_dir = self._lease_dir(task_id)
        lease = self._new_lease(task_id, owner)
        try:
            lease_dir.mkdir()
        except FileExistsError:
            current = self._read_lease(task_id)
            if current is not None and current.expires_at > self._clock():
                return None
            if current is None:
                try:
                    age = max(0.0, float(self._clock()) - lease_dir.stat().st_mtime)
                except OSError:
                    return None
                if age < min(5.0, self.ttl_seconds):
                    return None
            tombstone = lease_dir.with_name(
                f".{lease_dir.name}.stale.{uuid.uuid4().hex}"
            )
            try:
                os.rename(lease_dir, tombstone)
            except (FileNotFoundError, FileExistsError, OSError):
                return None
            try:
                lease_dir.mkdir()
            except FileExistsError:
                shutil.rmtree(tombstone, ignore_errors=True)
                return None
            shutil.rmtree(tombstone, ignore_errors=True)
        try:
            self._atomic_json(lease_dir / "metadata.json", asdict(lease))
        except Exception:
            shutil.rmtree(lease_dir, ignore_errors=True)
            raise
        return lease

    def renew(self, lease: TaskLease) -> Optional[TaskLease]:
        current = self._read_lease(lease.task_id)
        if current is None or current.token != lease.token:
            return None
        now = float(self._clock())
        renewed = TaskLease(
            task_id=current.task_id,
            owner=current.owner,
            token=current.token,
            claimed_at=current.claimed_at,
            expires_at=now + self.ttl_seconds,
        )
        self._atomic_json(
            self._lease_dir(lease.task_id) / "metadata.json",
            asdict(renewed),
        )
        return renewed

    def release(self, lease: TaskLease) -> bool:
        current = self._read_lease(lease.task_id)
        if current is None or current.token != lease.token:
            return False
        tombstone = self._lease_dir(lease.task_id).with_name(
            f".{self._key(lease.task_id)}.released.{uuid.uuid4().hex}"
        )
        try:
            os.rename(self._lease_dir(lease.task_id), tombstone)
        except OSError:
            return False
        shutil.rmtree(tombstone, ignore_errors=True)
        return True

    def complete(
        self,
        lease: TaskLease,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        current = self._read_lease(lease.task_id)
        if current is None or current.token != lease.token:
            return False
        payload = {
            "task_id": lease.task_id,
            "owner": lease.owner,
            "lease_token": lease.token,
            "completed_at": float(self._clock()),
            "metadata": dict(metadata or {}),
        }
        self._atomic_json(self._completed_path(lease.task_id), payload)
        self.release(lease)
        return True

    def claim_next(
        self,
        task_ids: Iterable[str],
        *,
        owner: str,
        is_durably_completed: Optional[Callable[[str], bool]] = None,
    ) -> Optional[TaskLease]:
        for task_id in task_ids:
            lease = self.claim(str(task_id), owner=owner)
            if lease is None:
                continue
            if is_durably_completed is None:
                return lease
            try:
                already_recorded = bool(is_durably_completed(lease.task_id))
            except Exception:
                self.release(lease)
                raise
            if not already_recorded:
                return lease
            if not self.complete(
                lease,
                {"recorded": True, "reconciled_from_durable_result": True},
            ):
                self.release(lease)
                raise RuntimeError(
                    f"could not reconcile durable result for task {lease.task_id}"
                )
        return None
