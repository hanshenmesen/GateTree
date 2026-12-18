"""
results.csv row writer.
"""
from __future__ import annotations

import asyncio
import csv
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from base.engine.logs import logger
from base.runtime.runner import LevelResult


_FIELDNAMES = [
    "task_id", "model",
    "oracle_resolved",            # pass@N: at least one branch resolved
    "success",                    # pass@N task success
    "avg1_passed",                # # of threads that resolved (numerator of avg@1 for this task)
    "reward", "attempts", "cost", "timestamp",
    "input_tokens", "output_tokens",
    "delegate_count", "submit_count", "error_count", "implementer_steps_total",
    "forced_cap", "forced_submit",
    "wall_clock_seconds", "active_llm_time_seconds",
    "n_solvers_total", "n_solvers_passed", "branch_rewards",
]


@contextmanager
def _csv_file_lock(csv_path: Path, *, exclusive: bool) -> Iterator[None]:
    """Serialize result reads/writes across processes sharing one filesystem."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = csv_path.with_name(f".{csv_path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock_file.fileno(), operation)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _csv_has_complete_task_unlocked(csv_path: Path, task_id: str) -> bool:
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return False
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("task_id") or "") != str(task_id):
                continue
            # DictReader fills missing trailing columns with None. Requiring the
            # last field prevents a crash-truncated append from being treated as
            # a durable task result.
            if row.get(_FIELDNAMES[-1]) is not None:
                return True
    return False


def csv_has_complete_task(csv_path: Path, task_id: str) -> bool:
    """Return whether a complete durable row already exists for ``task_id``."""

    csv_path = Path(csv_path)
    with _csv_file_lock(csv_path, exclusive=False):
        return _csv_has_complete_task_unlocked(csv_path, str(task_id))

async def save_csv_row(
    csv_path: Path,
    lock: asyncio.Lock,
    task_id: str,
    result: LevelResult,
) -> None:
    """Append one task's summary row to results.csv. Writes a header on
    first call (when the file is missing or empty)."""
    async with lock:
        try:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            with _csv_file_lock(csv_path, exclusive=True):
                if _csv_has_complete_task_unlocked(csv_path, task_id):
                    logger.warning(
                        "[SWEBenchOrchestra] skipping duplicate durable CSV row: "
                        f"{task_id}"
                    )
                    return

                need_header = not csv_path.exists() or csv_path.stat().st_size == 0
                if need_header:
                    with csv_path.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
                        writer.writeheader()
                        f.flush()
                        os.fsync(f.fileno())

                oracle_resolved = result.total_reward > 0
                with csv_path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
                    writer.writerow({
                        "task_id": task_id,
                        "model": result.model,
                        "oracle_resolved": oracle_resolved,
                        "success": oracle_resolved,
                        "avg1_passed": getattr(result, "n_solvers_passed", 0),
                        "reward": f"{result.total_reward:.4f}",
                        "attempts": result.steps,
                        "cost": f"{result.cost:.6f}",
                        "timestamp": result.timestamp,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "delegate_count": result.delegate_count,
                        "submit_count": result.submit_count,
                        "error_count": result.error_count,
                        "implementer_steps_total": result.implementer_steps_total,
                        "forced_cap": result.forced_cap,
                        "forced_submit": result.forced_submit,
                        "wall_clock_seconds": f"{result.wall_clock_seconds:.2f}",
                        "active_llm_time_seconds": f"{result.active_llm_time_seconds:.2f}",
                        "n_solvers_total": result.n_solvers_total,
                        "n_solvers_passed": result.n_solvers_passed,
                        "branch_rewards": json.dumps(
                            result.branch_rewards,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    })
                    f.flush()
                    os.fsync(f.fileno())
        except Exception as e:
            logger.error(f"[SWEBenchOrchestra] Failed to save CSV: {e}")
            raise
