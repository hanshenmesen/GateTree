# Adapted from FoundationAgents/AOrchestra:
# https://github.com/FoundationAgents/AOrchestra
#
# Copyright notice and license of the original project are retained
# in accordance with the Apache License, Version 2.0.
# This file includes modifications for the current project.

from __future__ import annotations

import asyncio
import copy
import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Set

from base.engine.async_llm import (
    LLMConfig,
    LLMsConfig,
    create_llm_instance,
    set_events_path,
)
from base.engine.logs import logger
from base.runtime.runner import LevelResult
from base.runtime.env import Environment
from src.config import SWEBenchOrchestraConfig
from src.branching import BranchManager
from src.branching.scaling import IndependentBranchManager
from src.gate import GateAgent
from src.planning import PlanRegulator
from src.prompts.swebench_global import SWEBenchPlannerPrompt
from src.results import csv_has_complete_task, save_csv_row
from src.scheduling import TaskLease, TaskLeaseStore
from src.runners.solver_thread import SWEBenchRunner
from src.shared_lessons import SharedLessons


def _task_concurrency_for_branch_limit(
    max_branch_concurrency: int,
    branch_count: int,
) -> int:
    """Translate a branch-slot limit into safe whole-task concurrency.

    A pass@N task starts all N isolated solver branches together. Flooring the
    division keeps the live branch count at or below the requested limit. One
    task is still allowed when the requested limit is smaller than N because a
    pass@N task cannot be split across unrelated scheduler waves safely.
    """
    limit = max(1, int(max_branch_concurrency))
    branches = max(1, int(branch_count))
    return max(1, limit // branches)


def _wall_clock_limit(cap_seconds: float) -> tuple[Optional[float], Optional[float]]:
    """Return asyncio timeout/deadline values for a configured task cap.

    Historical DeLM configs use ``0`` to disable the task wall-clock limit.
    ``asyncio.wait(..., timeout=0)`` instead means "poll immediately", so the
    configured sentinel must be translated to ``None`` at this boundary.
    """
    cap = float(cap_seconds or 0.0)
    if cap <= 0:
        return None, None
    return cap, time.perf_counter() + cap


def _gate_llm_config(base: LLMConfig) -> LLMConfig:
    """Derive a short, deterministic selector config from the task model.

    Gate selection is constrained JSON classification. Inheriting a planner's
    long-thinking settings wastes tokens and can exhaust the selector's output
    allowance before it emits JSON, forcing an avoidable deterministic fallback.
    """
    config = copy.deepcopy(base)
    config.temperature = 0.0
    config.reasoning_effort = None
    config.thinking = None
    extra_body = dict(config.extra_body)
    extra_body.pop("reasoning_effort", None)
    extra_body.pop("thinking", None)
    chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
    chat_template_kwargs["enable_thinking"] = False
    extra_body["chat_template_kwargs"] = chat_template_kwargs
    config.extra_body = extra_body
    return config


LevelSpec = Dict[str, Any]


class SWEBenchOrchestra:
    """Run the coding agents with an isolated environment supplied for each branch."""

    def __init__(
        self,
        config: SWEBenchOrchestraConfig,
        *,
        env_factory: Optional[Callable[[LevelSpec, int], Environment]] = None,
    ):
        self._env_factory = env_factory
        self.config = config
        self.planner_model = config.planner_model
        self.max_attempts = config.max_attempts

        trajectory_dir = config.trajectory_dir or (config.result_folder / "trajectories")
        csv_path = config.csv_summary_path or (config.result_folder / "results.csv")

        # Per-run events.jsonl: AsyncLLM appends one line per LLM call
        # (role / model / tokens / latency / task_id).
        self._events_path = Path(config.result_folder) / "events.jsonl"
        set_events_path(self._events_path)

        # GateTree dual mode is pass@2: conservative/exploratory are
        # independently submitted solver branches with separate containers and
        # budgets. They share Gate-approved evidence; ledger execution leases
        # remain branch-local so equal plans can run concurrently.
        self.dual_branch_enabled = config.dual_branch_enabled
        self.branch_count = (
            len(config.branch_profiles) if config.branch_profiles is not None
            else (2 if self.dual_branch_enabled else 1)
        )

        self._trajectory_dir = trajectory_dir
        self._csv_path = csv_path
        self._csv_lock = asyncio.Lock()
        self._lessons_root = config.result_folder / "lessons"
        self._task_leases = (
            TaskLeaseStore(
                config.task_lease_dir,
                ttl_seconds=config.task_lease_ttl_seconds,
            )
            if config.task_lease_dir is not None
            else None
        )
        self._task_lease_owner = f"{socket.gethostname()}:{os.getpid()}"

    def _branch_identity(self, thread_id: int) -> tuple[str, str]:
        """Return (branch_id, worker_profile) for the configured mode."""
        if self.config.branch_profiles is not None and self.config.branch_profiles != ["conservative", "exploratory"]:
            profile = self.config.branch_profiles[int(thread_id)]
            return f"{profile}:{int(thread_id)}", profile
        if not self.dual_branch_enabled:
            return "main", "standard"
        return (
            ("conservative", "conservative")
            if int(thread_id) == 0
            else ("exploratory", "exploratory")
        )

    def _sum_events_cost(
        self,
        level_id: str,
        thread_ids: Optional[Set[int]] = None,
    ) -> float:
        """Compatibility wrapper around structured usage recovery."""
        return self._sum_events_usage(
            level_id,
            thread_ids=thread_ids,
        )["cost"]

    def _sum_events_usage(
        self,
        level_id: str,
        thread_ids: Optional[Set[int]] = None,
    ) -> Dict[str, float]:
        """Aggregate returned LLM usage, optionally for selected branches."""
        totals = {
            "cost": 0.0,
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "error_count": 0.0,
        }
        if not self._events_path.exists():
            return totals
        wanted_tags: Optional[Set[str]] = None
        if thread_ids is not None:
            wanted_tags = {f"{level_id}#t{int(tid)}" for tid in thread_ids}
            if not wanted_tags:
                return totals
        prefix = f"{level_id}#"
        try:
            with self._events_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        event = json.loads(line)
                    except Exception:
                        continue
                    task_id = event.get("task_id")
                    if wanted_tags is not None:
                        if task_id not in wanted_tags:
                            continue
                    elif task_id != level_id and not (
                        isinstance(task_id, str)
                        and task_id.startswith(prefix)
                    ):
                        continue
                    totals["cost"] += float(event.get("cost", 0.0) or 0.0)
                    totals["input_tokens"] += float(event.get("prompt_tokens", 0) or 0)
                    totals["output_tokens"] += float(event.get("completion_tokens", 0) or 0)
                    if str(event.get("finish_reason") or "").lower() == "length":
                        totals["error_count"] += 1.0
        except Exception as exc:
            logger.warning(f"[SWEBenchOrchestra] event usage aggregation failed: {exc}")
        return totals

    @staticmethod
    def _reconcile_result_usage(
        result: LevelResult,
        event_usage: Mapping[str, float],
    ) -> LevelResult:
        """Include task-scoped roles such as GateAgent in branch accounting."""

        result.cost = max(
            float(result.cost),
            float(event_usage.get("cost", 0.0) or 0.0),
        )
        result.input_tokens = max(
            int(result.input_tokens),
            int(event_usage.get("input_tokens", 0.0) or 0.0),
        )
        result.output_tokens = max(
            int(result.output_tokens),
            int(event_usage.get("output_tokens", 0.0) or 0.0),
        )
        result.error_count = max(
            int(result.error_count),
            int(event_usage.get("error_count", 0.0) or 0.0),
        )
        return result

    @staticmethod
    def _aggregate_pass_results(
        per_thread: Dict[int, LevelResult],
        *,
        branch_count: int,
        recovered_stats: Optional[Mapping[str, float]] = None,
        cancelled_tids: Optional[Set[int]] = None,
    ) -> tuple[LevelResult, int]:
        """Aggregate independent grades without selecting a canonical branch."""

        if not per_thread:
            raise ValueError("per_thread must contain at least one completed branch")
        cancelled = set(cancelled_tids or ())
        recovered = dict(recovered_stats or {})
        branch_rewards = {
            str(tid): (
                float(per_thread[tid].total_reward)
                if tid in per_thread
                else None
            )
            for tid in range(int(branch_count))
        }
        graded_rewards = [
            reward for reward in branch_rewards.values() if reward is not None
        ]
        n_passed = sum(1 for reward in graded_rewards if reward > 0)
        ordered_results = [per_thread[tid] for tid in sorted(per_thread)]
        models = list(dict.fromkeys(result.model for result in ordered_results))

        aggregate = LevelResult(
            model=",".join(models),
            total_reward=max(graded_rewards, default=0.0),
            steps=(
                sum(result.steps for result in ordered_results)
                + int(recovered.get("sum_attempts", 0.0) or 0.0)
            ),
            done=(
                len(per_thread) == int(branch_count)
                and all(result.done for result in ordered_results)
            ),
            # Each branch already writes its own trajectory. Combining traces
            # here would imply that one branch is canonical.
            trace=[],
            cost=(
                sum(result.cost for result in ordered_results)
                + float(recovered.get("cost", 0.0) or 0.0)
            ),
            input_tokens=(
                sum(result.input_tokens for result in ordered_results)
                + int(recovered.get("input_tokens", 0.0) or 0.0)
            ),
            output_tokens=(
                sum(result.output_tokens for result in ordered_results)
                + int(recovered.get("output_tokens", 0.0) or 0.0)
            ),
            delegate_count=(
                sum(result.delegate_count for result in ordered_results)
                + int(recovered.get("delegate_count", 0.0) or 0.0)
            ),
            submit_count=(
                sum(result.submit_count for result in ordered_results)
                + int(recovered.get("submit_count", 0.0) or 0.0)
            ),
            error_count=(
                sum(result.error_count for result in ordered_results)
                + int(recovered.get("error_count", 0.0) or 0.0)
            ),
            implementer_steps_total=(
                sum(
                    result.implementer_steps_total
                    for result in ordered_results
                )
                + int(
                    recovered.get("implementer_steps_total", 0.0) or 0.0
                )
            ),
            forced_cap=(
                any(result.forced_cap for result in ordered_results)
                or bool(cancelled)
            ),
            forced_submit=(
                any(result.forced_submit for result in ordered_results)
                or bool(recovered.get("forced_submit", 0.0))
            ),
            wall_clock_seconds=max(
                max(result.wall_clock_seconds for result in ordered_results),
                float(recovered.get("max_wall_clock_seconds", 0.0) or 0.0),
            ),
            active_llm_time_seconds=(
                sum(
                    result.active_llm_time_seconds
                    for result in ordered_results
                )
                + float(
                    recovered.get("active_llm_time_seconds", 0.0) or 0.0
                )
            ),
            n_solvers_total=int(branch_count),
            n_solvers_passed=n_passed,
            branch_rewards=branch_rewards,
        )
        return aggregate, n_passed

    def _recover_partial_trajectory_stats(
        self,
        level_id: str,
        started_at_epoch: float,
        thread_ids: Optional[Set[int]] = None,
    ) -> Dict[str, float]:
        """Recover partial thread progress from trajectories written on cancellation.

        A task-level wall-clock cap can cancel all solver tasks before any of
        them returns a LevelResult to the orchestrator. The solver finally block
        still writes per-thread trajectories, so use them to avoid recording the
        aggregate row as a misleading zero-attempt infra failure.
        """
        stats: Dict[str, float] = {
            "thread_count": 0.0,
            "max_attempts": 0.0,
            "sum_attempts": 0.0,
            "cost": 0.0,
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "delegate_count": 0.0,
            "submit_count": 0.0,
            "error_count": 0.0,
            "implementer_steps_total": 0.0,
            "forced_submit": 0.0,
            "max_wall_clock_seconds": 0.0,
            "active_llm_time_seconds": 0.0,
        }
        try:
            if not self._trajectory_dir.exists():
                return stats

            safe_id = level_id.replace("/", "_")
            if thread_ids is None:
                paths = self._trajectory_dir.glob(f"{safe_id}_t*_*.json")
            else:
                paths = (
                    path
                    for tid in sorted(thread_ids)
                    for path in self._trajectory_dir.glob(
                        f"{safe_id}_t{int(tid)}_*.json"
                    )
                )
            for path in paths:
                try:
                    if path.stat().st_mtime + 2.0 < started_at_epoch:
                        continue
                    with path.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception:
                    continue

                attempts = data.get("total_attempts")
                if attempts is None:
                    attempts = len(data.get("attempts") or [])
                try:
                    attempts_f = float(attempts or 0.0)
                except (TypeError, ValueError):
                    attempts_f = 0.0

                try:
                    cost_f = float(data.get("total_cost") or 0.0)
                except (TypeError, ValueError):
                    cost_f = 0.0

                stats["thread_count"] += 1.0
                stats["max_attempts"] = max(stats["max_attempts"], attempts_f)
                stats["sum_attempts"] += attempts_f
                stats["cost"] += cost_f
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "delegate_count",
                    "submit_count",
                    "error_count",
                    "implementer_steps_total",
                    "active_llm_time_seconds",
                ):
                    try:
                        stats[key] += float(data.get(key) or 0.0)
                    except (TypeError, ValueError):
                        pass
                stats["forced_submit"] = max(
                    stats["forced_submit"],
                    1.0 if data.get("forced_submit") else 0.0,
                )
                try:
                    wall = float(data.get("wall_clock_seconds") or 0.0)
                except (TypeError, ValueError):
                    wall = 0.0
                stats["max_wall_clock_seconds"] = max(
                    stats["max_wall_clock_seconds"],
                    wall,
                )
        except Exception as e:
            logger.warning(
                f"[SWEBenchOrchestra] [{level_id}] partial trajectory recovery failed: {e}"
            )
        return stats

    def make_env(self, level: LevelSpec, thread_id: int = 0) -> Environment:
        """Build an isolated environment for one branch of a caller-provided task."""
        if self._env_factory is None:
            raise ValueError("Pass env_factory(level, thread_id) to the orchestrator.")
        return self._env_factory(level, thread_id)

    async def run(self, levels: List[LevelSpec], max_concurrency: int = 1):
        """Run one framework task with conservative/exploratory branches.

        Each branch gets an isolated environment and its
        own SWEBenchRunner instance. Both branches share the per-task Gate.
        asyncio.gather wraps the branch runners; the per-task wall-
        clock cap wraps the gather (so the cap is shared across threads, not
        per-thread).

        GateTree dual mode uses DeLM-compatible pass@2 aggregation:
        final_reward=max(branch rewards), while avg@1 counts both grades.
        Per-branch costs / tokens / wall / active time are summed.
        """
        branch_count = self.branch_count
        requested_branch_limit = max(1, int(max_concurrency))
        task_concurrency = _task_concurrency_for_branch_limit(
            requested_branch_limit,
            branch_count,
        )
        effective_branch_limit = task_concurrency * branch_count
        if requested_branch_limit < branch_count:
            logger.warning(
                "[SWEBenchOrchestra] max_concurrency is measured in branch slots; "
                f"requested={requested_branch_limit} cannot fit one pass@{branch_count} "
                f"task, so one task ({effective_branch_limit} branches) will run."
            )
        elif effective_branch_limit < requested_branch_limit:
            logger.info(
                "[SWEBenchOrchestra] branch-slot limit is not divisible by branch count; "
                f"requested={requested_branch_limit}, effective={effective_branch_limit}."
            )
        logger.info(
            "[SWEBenchOrchestra] concurrency contract: "
            f"branch_limit={requested_branch_limit}, branches_per_task={branch_count}, "
            f"task_concurrency={task_concurrency}, effective_branch_limit={effective_branch_limit}"
        )
        semaphore = asyncio.Semaphore(task_concurrency)
        results = {}
        recorded_level_ids: Set[str] = set()
        # task_token_budget is per branch, not split across branches.
        budget_per_thread = self.config.task_token_budget

        async def _run_one_thread(level: LevelSpec, thread_id: int, shared_lessons,
                                  plan_regulator: Optional[PlanRegulator] = None,
                                  branch_manager: Optional[BranchManager] = None,
                                  wall_clock_deadline_perf: Optional[float] = None) -> Optional[LevelResult]:
            """Spawn a single solver for `level` on thread `thread_id`. Returns LevelResult or None."""
            env = None
            level_id = level.get("id", str(level))
            try:
                branch_id, worker_profile = self._branch_identity(thread_id)
                env = self.make_env(level, thread_id=thread_id)
                logger.info(f"[SWEBenchOrchestra] [t{thread_id}] resetting env for {level_id}")
                await env.reset()
                runner = SWEBenchRunner(
                    planner_model=self.config.planner_model,
                    implementer_model=self.config.implementer_model,
                    max_attempts=self.config.max_attempts,
                    probe_max_steps=self.config.probe_max_steps,
                    delegation_max_steps=self.config.delegation_max_steps,
                    protected_implementation_steps=self.config.protected_implementation_steps,
                    emergency_patch_steps=self.config.emergency_patch_steps,
                    require_source_patch_for_submit=self.config.require_source_patch_for_submit,
                    require_valid_patch_for_submit=self.config.require_valid_patch_for_submit,
                    require_current_revision_verification_for_submit=(
                        self.config.require_current_revision_verification_for_submit
                    ),
                    prompt_builder=SWEBenchPlannerPrompt,
                    trajectory_dir=self._trajectory_dir,
                    csv_summary_path=None,
                    task_token_budget=budget_per_thread,
                    implementer_max_memory=self.config.implementer_max_memory,
                    implementer_max_obs_chars=self.config.implementer_max_obs_chars,
                    implementer_max_thinking_chars=self.config.implementer_max_thinking_chars,
                    implementer_max_summary_chars=self.config.implementer_max_summary_chars,
                    memory_summary_max_tokens=self.config.memory_summary_max_tokens,
                    implementer_max_tokens=self.config.implementer_max_tokens,
                    summarizer_model=self.config.summarizer_model,
                    memory_compaction_mode=self.config.memory_compaction_mode,
                    shared_lessons_implementer_window_tokens=self.config.shared_lessons_implementer_window_tokens,
                    shared_lessons_planner_window_tokens=self.config.shared_lessons_planner_window_tokens,
                    shared_lessons_render_mode=self.config.shared_lessons_render_mode,
                    planner_max_tokens=self.config.planner_max_tokens,
                    planner_reasoning_effort=self.config.planner_reasoning_effort,
                    planner_step_timeout=self.config.planner_step_timeout,
                    planner_step_timeout_retries=self.config.planner_step_timeout_retries,
                    patch_ready_checkpoint_enabled=self.config.patch_ready_checkpoint_enabled,
                    patch_ready_auto_finish_after_steps=(
                        self.config.patch_ready_auto_finish_after_steps
                    ),
                    peer_patch_checkpoint_enabled=self.config.peer_patch_checkpoint_enabled,
                    implementer_fast_finish_prompt_enabled=self.config.implementer_fast_finish_prompt_enabled,
                    peer_patch_protocol_enabled=self.config.peer_patch_protocol_enabled,
                    patch_summary_timing_rule_enabled=self.config.patch_summary_timing_rule_enabled,
                    patch_summary_finish_handoff_enabled=self.config.patch_summary_finish_handoff_enabled,
                    implementer_strategy_prompt_enabled=self.config.implementer_strategy_prompt_enabled,
                    prompt_cache_enabled=self.config.prompt_cache_enabled,
                    prompt_cache_min_prefix_chars=self.config.prompt_cache_min_prefix_chars,
                    persistent_worker_enabled=self.config.persistent_worker_enabled,
                    gate_worker_continuation_enabled=(
                        self.config.gate_worker_continuation_enabled
                    ),
                    gate_worker_max_continuation_chunks=(
                        self.config.gate_worker_max_continuation_chunks
                    ),
                    implementer_max_commands_per_turn=self.config.implementer_max_commands_per_turn,
                    thread_id=thread_id,
                    branch_id=branch_id,
                    worker_profile=worker_profile,
                    branch_manager=branch_manager,
                    plan_regulator=plan_regulator,
                    n_threads=branch_count,
                    shared_lessons=shared_lessons,
                    write_csv=False,
                    step_timeout=self.config.step_timeout,
                    step_timeout_retries=self.config.step_timeout_retries,
                    exec_timeout=self.config.docker_timeout + 60,
                    wall_clock_deadline_perf=wall_clock_deadline_perf,
                    grading_reserve_seconds=self.config.grading_reserve_seconds,
                    note_verifier_mode=self.config.note_verifier_mode,
                )
                result = await runner.run(None, env)
                # The branch runner owns Planner/Worker objects, while the
                # task-level GateAgent is shared outside it. Reconcile against
                # the authoritative event stream so GateAgent calls are
                # included in normal (not only recovery-path) cost reporting.
                event_usage = self._sum_events_usage(
                    level_id,
                    thread_ids={thread_id},
                )
                return self._reconcile_result_usage(result, event_usage)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                import traceback
                logger.error(f"[SWEBenchOrchestra] [t{thread_id}] {level_id} failed: {e}")
                logger.error(f"[SWEBenchOrchestra] Traceback:\n{traceback.format_exc()}")
                return None
            finally:
                if env and hasattr(env, "close"):
                    try:
                        await env.close()
                    except Exception as cleanup_err:
                        logger.warning(f"[SWEBenchOrchestra] [t{thread_id}] cleanup error for {level_id}: {cleanup_err}")

        async def run_level(level):
            level_id = level.get("id", str(level))
            async with semaphore:
                level_started_at_epoch = time.time()
                start_stagger = max(
                    0.0,
                    float(self.config.branch_start_stagger_seconds or 0.0),
                )
                stagger_msg = f", start_stagger={start_stagger:.1f}s" if start_stagger else ""
                mode_label = (
                    "conservative + exploratory"
                    if self.dual_branch_enabled
                    else "main / standard Worker"
                )
                if self.config.branch_profiles is not None:
                    mode_label = " + ".join(self.config.branch_profiles)
                logger.info(
                    f"[SWEBenchOrchestra] [{level_id}] spawning {branch_count} branch runner(s) "
                    f"({mode_label}{stagger_msg})"
                )
                branch_manager = None
                if self.dual_branch_enabled or self.config.branch_profiles is not None:
                    custom_profiles = self.config.branch_profiles is not None and self.config.branch_profiles != ["conservative", "exploratory"]
                    manager_type = IndependentBranchManager if custom_profiles else BranchManager
                    extra = {"profiles": self.config.branch_profiles} if custom_profiles else {}
                    branch_manager = manager_type(
                        **extra,
                        task_id=level_id,
                        root_context={"task_id": level_id, "branch_count": branch_count},
                        audit_path=(
                            self.config.result_folder
                            / "branch_events"
                            / f"{level_id.replace('/', '_')}.jsonl"
                        ),
                    )
                lessons_path = self._lessons_root / f"{level_id.replace('/', '_')}.jsonl"
                feature_flags = {
                    "tried_admission_filter": self.config.tried_admission_filter,
                    "patch_summary_enabled": self.config.patch_summary_enabled,
                    "claims_enabled": self.config.claims_enabled,
                    "patch_summary_latest_wins_enabled": self.config.patch_summary_latest_wins_enabled,
                    "patch_summary_lifecycle_enabled": self.config.patch_summary_lifecycle_enabled,
                }
                shared_store = SharedLessons(
                    task_id=level_id,
                    file_path=lessons_path,
                    feature_flags=feature_flags,
                )
                gate_llm = None
                if self.config.gate_selection_mode == "llm":
                    gate_model = self.config.gate_model or self.config.planner_model
                    gate_llm = create_llm_instance(
                        _gate_llm_config(LLMsConfig.default().get(gate_model)),
                        role="GateAgent",
                    )
                shared_lessons = GateAgent(
                    shared_store,
                    control_mode=self.config.gate_control_mode,
                    selection_mode=self.config.gate_selection_mode,
                    selector_llm=gate_llm,
                    selection_min_tokens=self.config.gate_selection_min_tokens,
                    selection_max_tokens=self.config.gate_selection_max_tokens,
                    selection_completion_tokens=(
                        self.config.gate_selection_completion_tokens
                    ),
                    selection_timeout_seconds=(
                        self.config.gate_selection_timeout_seconds
                    ),
                    submit_judge_enabled=(
                        self.config.gate_submit_judge_enabled
                    ),
                    submit_judge_llm=gate_llm,
                    submit_judge_completion_tokens=(
                        self.config.gate_submit_judge_completion_tokens
                    ),
                    submit_judge_timeout_seconds=(
                        self.config.gate_submit_judge_timeout_seconds
                    ),
                    audit_path=(
                        self.config.result_folder
                        / "gate_events"
                        / f"{level_id.replace('/', '_')}.jsonl"
                    ),
                )
                # Branches share Gate evidence, not invalidation state. A weak or
                # incomplete execution in one isolated container must not block
                # the peer solver from independently trying a similar plan.
                branch_plan_regulators = {
                    tid: PlanRegulator() for tid in range(branch_count)
                }
                cap = self.config.task_max_wall_clock_seconds
                wait_timeout, deadline_perf = _wall_clock_limit(cap)

                if start_stagger > 0 and branch_count > 1:
                    max_stagger = (
                        max(0.0, float(cap) - 120.0) / (branch_count - 1)
                        if wait_timeout is not None
                        else start_stagger
                    )
                    if wait_timeout is not None and start_stagger > max_stagger:
                        logger.warning(
                            f"[SWEBenchOrchestra] [{level_id}] branch_start_stagger_seconds="
                            f"{start_stagger:.1f}s too large for cap={cap}s/branches={branch_count}; "
                            f"clamping to {max_stagger:.1f}s so branch {branch_count - 1} keeps "
                            ">=120s of runtime"
                        )
                        start_stagger = max_stagger

                async def _log_shared_lessons_stats() -> None:
                    """Log render-window stats once per task for shared-lessons tuning."""
                    try:
                        implementer_w = self.config.shared_lessons_implementer_window_tokens
                        planner_w = self.config.shared_lessons_planner_window_tokens
                        implementer_stats = await shared_lessons.get_stats(window_tokens=implementer_w)
                        planner_stats = await shared_lessons.get_stats(window_tokens=planner_w)
                        logger.info(
                            f"[SharedLessons] [{level_id}] "
                            f"implementer_window={implementer_stats} planner_window={planner_stats}"
                        )
                    except Exception as stats_err:
                        logger.warning(
                            f"[SharedLessons] [{level_id}] stats unavailable: {stats_err}"
                        )
                    try:
                        lifecycle_path = self._lessons_root / (
                            f"{level_id.replace('/', '_')}_lifecycle.jsonl"
                        )
                        await shared_lessons.write_lifecycle_summary(lifecycle_path)
                    finally:
                        shared_lessons.close()

                async def _run_one_thread_after_stagger(
                    level: LevelSpec,
                    thread_id: int,
                    shared_lessons,
                    plan_regulator: Optional[PlanRegulator],
                    wall_clock_deadline_perf: Optional[float] = None,
                ) -> Optional[LevelResult]:
                    delay = start_stagger * int(thread_id)
                    if delay > 0:
                        logger.info(
                            f"[SWEBenchOrchestra] [{level_id}] [t{thread_id}] "
                            f"delaying start by {delay:.1f}s"
                        )
                        await asyncio.sleep(delay)
                    return await _run_one_thread(
                        level,
                        thread_id,
                        shared_lessons,
                        plan_regulator,
                        branch_manager,
                        wall_clock_deadline_perf=wall_clock_deadline_perf,
                    )

                tasks = [
                    asyncio.ensure_future(
                        _run_one_thread_after_stagger(
                            level,
                            tid,
                            shared_lessons,
                            branch_plan_regulators[tid],
                            deadline_perf,
                        )
                    )
                    for tid in range(branch_count)
                ]
                done: Set[asyncio.Task] = set()
                pending: Set[asyncio.Task] = set(tasks)
                peer_success_cancelled_tids: Set[int] = set()
                while pending:
                    live_timeout = (
                        None
                        if deadline_perf is None
                        else max(0.0, deadline_perf - time.perf_counter())
                    )
                    newly_done, pending = await asyncio.wait(
                        pending,
                        timeout=live_timeout,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not newly_done:
                        break
                    done.update(newly_done)
                    successful = False
                    for completed in newly_done:
                        if completed.cancelled():
                            continue
                        try:
                            branch_result = completed.result()
                        except Exception:
                            continue
                        if (
                            isinstance(branch_result, LevelResult)
                            and float(branch_result.total_reward or 0.0) > 0
                        ):
                            successful = True
                            break
                    if successful and pending:
                        peer_success_cancelled_tids = {
                            tid for tid, task in enumerate(tasks) if task in pending
                        }
                        logger.info(
                            f"[SWEBenchOrchestra] [{level_id}] official branch "
                            f"success; cancelling {len(pending)} unfinished peer "
                            "solver(s) to stop portfolio token spend"
                        )
                        for task in pending:
                            task.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                        pending = set()
                        break
                if pending:
                    logger.warning(
                        f"[SWEBenchOrchestra] [{level_id}] hit wall-clock cap ({cap}s); "
                        f"cancelling {len(pending)} unfinished solver(s), keeping "
                        f"{len(done)} completed"
                    )
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                raw_results = []
                for t in tasks:
                    if t.cancelled():
                        raw_results.append(None)
                    else:
                        try:
                            raw_results.append(t.result())
                        except Exception as e:
                            raw_results.append(e)
                cancelled_tids = {
                    tid for tid, task in enumerate(tasks) if task.cancelled()
                }
                cap_cancelled_tids = cancelled_tids.difference(
                    peer_success_cancelled_tids
                )

                per_thread: Dict[int, LevelResult] = {}
                for tid, r in enumerate(raw_results):
                    if isinstance(r, LevelResult):
                        per_thread[tid] = r
                    elif isinstance(r, Exception):
                        logger.warning(f"[SWEBenchOrchestra] [t{tid}] {level_id} exception: {r}")

                if not per_thread:
                    partial_stats = self._recover_partial_trajectory_stats(
                        level_id,
                        started_at_epoch=level_started_at_epoch,
                    )
                    event_usage = self._sum_events_usage(level_id)
                    for key in ("cost", "input_tokens", "output_tokens", "error_count"):
                        partial_stats[key] = max(
                            float(partial_stats.get(key, 0.0) or 0.0),
                            float(event_usage.get(key, 0.0) or 0.0),
                        )
                    recovered_steps = int(
                        partial_stats.get("sum_attempts", 0.0) or 0.0
                    )
                    if recovered_steps > 0:
                        logger.warning(
                            f"[SWEBenchOrchestra] [{level_id}] recovered partial progress "
                            f"from {int(partial_stats.get('thread_count', 0.0))} trajectory "
                            f"file(s): max_attempts={recovered_steps}, "
                            f"sum_attempts={int(partial_stats.get('sum_attempts', 0.0))}"
                        )
                    logger.warning(
                        f"[SWEBenchOrchestra] [{level_id}] all {branch_count} branches failed/cancelled "
                        f"(cap={cap}s, pending={len(pending)}); recording reward-0 fail row "
                        f"(cost=${partial_stats['cost']:.4f} recovered)"
                    )
                    fail_result = LevelResult(
                        model=self.planner_model,
                        total_reward=0.0,
                        steps=recovered_steps,
                        done=False,
                        trace=[],
                        cost=partial_stats["cost"],
                        input_tokens=int(partial_stats["input_tokens"]),
                        output_tokens=int(partial_stats["output_tokens"]),
                        delegate_count=int(partial_stats["delegate_count"]),
                        submit_count=int(partial_stats["submit_count"]),
                        error_count=int(partial_stats["error_count"]),
                        implementer_steps_total=int(
                            partial_stats["implementer_steps_total"]
                        ),
                        forced_cap=bool(cancelled_tids),
                        forced_submit=bool(partial_stats["forced_submit"]),
                        wall_clock_seconds=max(
                            float(cap) if pending else 0.0,
                            partial_stats["max_wall_clock_seconds"],
                        ),
                        active_llm_time_seconds=partial_stats[
                            "active_llm_time_seconds"
                        ],
                        n_solvers_total=branch_count,
                        n_solvers_passed=0,
                        branch_rewards={
                            str(tid): None for tid in range(branch_count)
                        },
                    )
                    results[level_id] = fail_result
                    try:
                        await save_csv_row(self._csv_path, self._csv_lock, level_id, fail_result)
                        recorded_level_ids.add(level_id)
                    except Exception as e:
                        logger.error(f"[SWEBenchOrchestra] [{level_id}] fail-row CSV write failed: {e}")
                    await _log_shared_lessons_stats()
                    return

                missing_tids = {
                    tid for tid in range(branch_count) if tid not in per_thread
                }
                recovered_stats: Dict[str, float] = {}
                if missing_tids:
                    recovered_stats = self._recover_partial_trajectory_stats(
                        level_id,
                        started_at_epoch=level_started_at_epoch,
                        thread_ids=missing_tids,
                    )
                    event_usage = self._sum_events_usage(
                        level_id,
                        thread_ids=missing_tids,
                    )
                    for key in ("cost", "input_tokens", "output_tokens", "error_count"):
                        recovered_stats[key] = max(
                            float(recovered_stats.get(key, 0.0) or 0.0),
                            float(event_usage.get(key, 0.0) or 0.0),
                        )
                    if any(recovered_stats.values()):
                        logger.warning(
                            f"[SWEBenchOrchestra] [{level_id}] partial cap: recovered "
                            f"cost=${recovered_stats.get('cost', 0.0):.4f}, "
                            f"attempts={int(recovered_stats.get('sum_attempts', 0.0))}, "
                            f"implementer_steps="
                            f"{int(recovered_stats.get('implementer_steps_total', 0.0))} "
                            f"from missing thread(s) {sorted(missing_tids)}"
                        )

                aggregate, n_passed = self._aggregate_pass_results(
                    per_thread,
                    branch_count=branch_count,
                    recovered_stats=recovered_stats,
                    cancelled_tids=cap_cancelled_tids,
                )
                if peer_success_cancelled_tids and n_passed:
                    aggregate.done = True
                selected_reward = aggregate.total_reward

                logger.info(
                    f"[SWEBenchOrchestra] [{level_id}] pass@{branch_count} reward={selected_reward} "
                    f"(branches_passed={n_passed}/{branch_count}, "
                    f"branch_rewards={aggregate.branch_rewards}, "
                    f"cost=${aggregate.cost:.4f})"
                )
                results[level_id] = aggregate

                # Aggregate CSV write (single row for this task)
                try:
                    await save_csv_row(
                        self._csv_path, self._csv_lock, level_id, aggregate
                    )
                    recorded_level_ids.add(level_id)
                except Exception as e:
                    logger.error(f"[SWEBenchOrchestra] [{level_id}] CSV write failed: {e}")
                await _log_shared_lessons_stats()

                if len(per_thread) >= 2:
                    try:
                        from src.metrics import write_divergence_summary
                        div_path = self._trajectory_dir / f"{level_id.replace('/', '_')}_divergence.json"
                        write_divergence_summary(div_path, level_id, per_thread)
                    except Exception as e:
                        logger.warning(
                            f"[SWEBenchOrchestra] [{level_id}] divergence-metrics write failed: {e}"
                        )

        # Optional distributed mode: workers claim from one shared task universe
        # only when they have local capacity, so a fast node naturally steals
        # remaining work without pre-claiming a long local queue.
        if self._task_leases is not None:
            levels_by_id = {
                str(level.get("id", str(level))): level for level in levels
            }
            ordered_ids = tuple(levels_by_id)

            async def _renew_lease(
                lease: TaskLease,
                stopped: asyncio.Event,
                lost: asyncio.Event,
            ) -> None:
                interval = max(
                    1.0,
                    min(self._task_leases.ttl_seconds / 3.0, 300.0),
                )
                current = lease
                while not stopped.is_set():
                    try:
                        await asyncio.wait_for(stopped.wait(), timeout=interval)
                        break
                    except asyncio.TimeoutError:
                        renewed = self._task_leases.renew(current)
                        if renewed is None:
                            logger.error(
                                "[SWEBenchOrchestra] lost task lease while work "
                                f"was active: {lease.task_id}"
                            )
                            lost.set()
                            break
                        current = renewed

            async def _lease_worker(worker_index: int) -> None:
                owner = f"{self._task_lease_owner}:w{worker_index}"
                while True:
                    lease = self._task_leases.claim_next(
                        ordered_ids,
                        owner=owner,
                        is_durably_completed=lambda task_id: csv_has_complete_task(
                            self._csv_path,
                            task_id,
                        ),
                    )
                    if lease is None:
                        return
                    stopped = asyncio.Event()
                    lost = asyncio.Event()
                    renewer = asyncio.create_task(
                        _renew_lease(lease, stopped, lost)
                    )
                    run_task = asyncio.create_task(
                        run_level(levels_by_id[lease.task_id])
                    )
                    lease_lost = asyncio.create_task(lost.wait())
                    try:
                        done, _ = await asyncio.wait(
                            (run_task, lease_lost),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if lease_lost in done and lost.is_set():
                            run_task.cancel()
                            await asyncio.gather(run_task, return_exceptions=True)
                            raise RuntimeError(
                                f"task lease lost during execution: {lease.task_id}"
                            )
                        lease_lost.cancel()
                        await asyncio.gather(lease_lost, return_exceptions=True)
                        await run_task
                    except BaseException:
                        self._task_leases.release(lease)
                        raise
                    finally:
                        stopped.set()
                        if not lease_lost.done():
                            lease_lost.cancel()
                            await asyncio.gather(
                                lease_lost,
                                return_exceptions=True,
                            )
                        await renewer
                    result = results.get(lease.task_id)
                    if result is None or lease.task_id not in recorded_level_ids:
                        self._task_leases.release(lease)
                    else:
                        completed = self._task_leases.complete(
                            lease,
                            {
                                "recorded": True,
                                "success": bool(result.total_reward > 0),
                            },
                        )
                        if not completed:
                            logger.error(
                                "[SWEBenchOrchestra] could not finalize task lease "
                                f"after CSV persistence: {lease.task_id}"
                            )

            tasks = [
                asyncio.create_task(_lease_worker(index))
                for index in range(task_concurrency)
            ]
            gather_results = await asyncio.gather(*tasks, return_exceptions=True)
            for index, value in enumerate(gather_results):
                if isinstance(value, Exception):
                    logger.error(
                        "[SWEBenchOrchestra] distributed lease worker "
                        f"{index} failed: {value}"
                    )
        else:
            tasks = [asyncio.create_task(run_level(level)) for level in levels]
            gather_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Check for any unhandled exceptions from gather
            for i, res in enumerate(gather_results):
                if isinstance(res, Exception):
                    level_id = levels[i].get("id", str(levels[i]))
                    logger.error(f"[SWEBenchOrchestra] Unhandled exception for {level_id}: {res}")
                    if level_id not in results:
                        results[level_id] = None

        total = len(results)
        selected_pass_count = sum(1 for r in results.values() if r and r.total_reward > 0)
        passed_threads = sum((r.n_solvers_passed or 0) for r in results.values() if r)
        total_threads = sum((r.n_solvers_total or 0) if r else self.branch_count
                            for r in results.values())
        avg1 = (passed_threads / total_threads) if total_threads else 0.0

        logger.info(f"\n{'='*60}")
        logger.info(f"SWE-bench Summary:")
        logger.info(f"  Total tasks: {total}")
        logger.info(f"  avg@1 (per-thread, leaderboard-comparable): "
                    f"{passed_threads}/{total_threads} = {avg1*100:.1f}%")
        logger.info(
            f"  pass@{self.branch_count} (oracle any-branch success): "
            f"{selected_pass_count}/{total}"
        )
        logger.info(f"{'='*60}")

        return results
