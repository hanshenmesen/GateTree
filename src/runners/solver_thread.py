"""
Single solver thread for SWE-bench.
"""
from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any, List, Optional

from base.engine.async_llm import (
    LLMConfig,
    LLMsConfig,
    create_llm_instance,
    current_task_id,
    current_task_latencies_ms,
    get_task_token_usage,
    start_task_token_budget,
    start_task_work_deadline,
)
from base.engine.logs import logger
from base.runtime.env import BasicInfo, Environment
from base.runtime.runner import Runner, StepRecord, LevelResult
from src.agents.planner_agent import PlannerAgent, PlannerStepTimeoutExhausted
from src.gate.control import DirectiveAction
from src.prompts.swebench_global import SWEBenchPlannerPrompt
from src.planning import PlanRegulator
from src.results import save_csv_row, save_trajectory
from src.repo_state import inspect_repo_patch
from src.runners.implementer_runner import SWEBenchImplementerRunner
from src.shared_lessons import SharedLessons
from src.swebench_modes import SWEBENCH_GLOBAL_MODE
from src.tools.delegate import DelegateTaskTool
from src.tools.submit import SubmitTool


def _planner_llm_config(
    base_config: LLMConfig,
    reasoning_effort: Optional[str],
) -> LLMConfig:
    """Return a role-local config without mutating the shared model config."""
    planner_config = copy.deepcopy(base_config)
    if reasoning_effort is not None:
        planner_config.reasoning_effort = reasoning_effort
        chat_template_kwargs = planner_config.extra_body.get("chat_template_kwargs")
        if (
            isinstance(chat_template_kwargs, dict)
            and "reasoning_effort" in chat_template_kwargs
        ):
            chat_template_kwargs["reasoning_effort"] = reasoning_effort
    return planner_config


class SWEBenchRunner(Runner):
    """Runner for PlannerAgent with ImplementerAgent delegation for SWE-bench."""

    @staticmethod
    def _apply_branch_step_budget(
        env: Environment,
        *,
        limit: int,
        used: int,
    ) -> int:
        """Clamp the next delegation to this solver branch's remaining steps."""
        remaining = max(0, int(limit) - max(0, int(used)))
        config = getattr(env, "config", None)
        if config is not None:
            config.max_steps = remaining
        return remaining

    @staticmethod
    def _can_grant_patch_extension(
        *,
        require_source_patch: bool,
        patch_state: str,
        already_granted: bool,
        emergency_patch_steps: int,
        before_work_deadline: bool,
        task_token_budget: int,
        live_tokens: int,
    ) -> bool:
        """Allow exactly one bounded patch-only extension while resources remain."""
        return bool(
            require_source_patch
            and patch_state == "none"
            and not already_granted
            and emergency_patch_steps > 0
            and before_work_deadline
            and (not task_token_budget or live_tokens < task_token_budget)
        )

    @staticmethod
    async def _submit_and_record(
        submit: SubmitTool,
        history: List[StepRecord],
        *,
        reason: str,
        raw_response: str = "[forced_submit]",
    ) -> tuple[float, bool]:
        """Force-grade a valid partial deliverable and preserve audit state."""
        failed = False
        try:
            force_grade = getattr(submit, "force_grade", None)
            if callable(force_grade):
                result = await force_grade(reason=reason)
            else:
                # Compatibility for custom submit surfaces that predate the
                # explicit terminal force-grade protocol.
                result = await submit(reason=reason)
        except Exception as exc:
            failed = True
            logger.error(
                f"[SWEBenchOrchestra] Forced submit failed: {exc}",
                exc_info=True,
            )
            result = {
                "success": False,
                "reward": 0.0,
                "done": True,
                "error": str(exc),
            }

        failed = failed or bool(result.get("error"))
        result["forced_evidence_bypass"] = True
        reward = float(result.get("reward", 0.0) or 0.0)
        history.append(
            StepRecord(
                observation={},
                action={
                    "action": "submit",
                    "params": {"reason": reason},
                    "result": result,
                    "forced_submit": True,
                    "forced_evidence_bypass": True,
                },
                reward=reward,
                raw_response=raw_response,
                done=bool(result.get("done", True)),
                info=result,
            )
        )
        return reward, failed

    @staticmethod
    def _structured_completion_ready(result: Any) -> bool:
        """Return true only for a done patch with complete requirement evidence."""
        if not isinstance(result, dict) or result.get("error"):
            return False
        finish = result.get("finish_result") or {}
        evidence = result.get("execution_evidence") or {}
        explicit_done = bool(
            str(finish.get("status", "")).lower() == "done"
            and not (finish.get("issues") or [])
        )
        synthetic_patch_ready = bool(finish.get("patch_ready_auto_finish"))
        failure_type = str(evidence.get("failure_type") or "").strip().upper()
        return bool(
            (explicit_done or synthetic_patch_ready)
            and evidence.get("coverage_complete")
            and failure_type == "READY"
            and evidence.get("patch_state") == "nonempty"
            and evidence.get("patch_valid")
        )

    @classmethod
    def _structured_submission_candidate(cls, result: Any) -> bool:
        """Let the semantic Gate review verified bookkeeping-edge candidates.

        Deterministic completion remains strict.  The LLM Gate additionally sees
        completed delegation handoffs whose only defect is incomplete
        requirement-ID bookkeeping or a missing explicit ``finish done``.  A
        partial handoff is only a candidate: it still needs a valid source patch,
        a passed current-revision check, no observed failure, and explicit LLM
        Gate approval before the normal evidence-gated submit surface is called.
        """
        if cls._structured_completion_ready(result):
            return True
        if not isinstance(result, dict) or result.get("error"):
            return False
        finish = result.get("finish_result") or {}
        evidence = result.get("execution_evidence") or {}
        semantic_handoff = str(finish.get("status", "")).lower() in {
            "done",
            "partial",
        }
        passed_checks = tuple(evidence.get("passed_checks") or ())
        failed_checks = tuple(evidence.get("failed_checks") or ())
        failure_type = str(evidence.get("failure_type") or "").strip().upper()
        return bool(
            semantic_handoff
            and failure_type in {"READY", "COVERAGE_INCOMPLETE"}
            and str(evidence.get("validation_status") or "").lower() == "passed"
            and passed_checks
            and not failed_checks
            and evidence.get("patch_state") == "nonempty"
            and evidence.get("patch_valid")
        )

    @staticmethod
    async def _submit_ready_and_record(
        submit: SubmitTool,
        history: List[StepRecord],
        *,
        reason: str = "structured_completion_ready",
    ) -> tuple[float, bool, bool]:
        """Submit a verified completion immediately, preserving normal evidence gates."""
        failed = False
        try:
            result = await submit(reason=reason)
        except Exception as exc:
            failed = True
            logger.error(
                f"[SWEBenchOrchestra] Ready submit failed: {exc}",
                exc_info=True,
            )
            result = {
                "success": False,
                "reward": 0.0,
                "done": False,
                "error": str(exc),
            }
        failed = failed or bool(result.get("error"))
        reward = float(result.get("reward", 0.0) or 0.0)
        terminal = bool(result.get("done", False))
        history.append(
            StepRecord(
                observation={},
                action={
                    "action": "submit",
                    "params": {"reason": reason},
                    "result": result,
                    "forced_submit": False,
                },
                reward=reward,
                raw_response="[structured_completion_submit]",
                done=terminal,
                info=result,
            )
        )
        return reward, failed, terminal

    @staticmethod
    async def _planner_timeout_fallback(
        planner_agent: PlannerAgent,
        delegate: DelegateTaskTool,
        *,
        remaining_steps: int,
    ) -> tuple[dict[str, Any], str]:
        """Give the retained Worker one bounded, deterministic recovery turn.

        The fallback consumes no additional Planner call. It is deliberately
        generic: current artifact, structured failures, and acceptance evidence
        determine the work rather than benchmark-specific heuristics.
        """

        state = planner_agent.plan_state
        unresolved = tuple(dict.fromkeys(
            (*state.requirements_remaining, *state.missing_requirement_ids)
        ))
        branch_policy = (
            "Preserve the narrowest supported approach and falsify its causal "
            "hypothesis with the smallest relevant check."
            if planner_agent.branch_id == "conservative"
            else "Use an evidence-backed alternative hypothesis; avoid repeating "
            "the peer or the last falsified approach."
        )
        task_instruction = (
            "DETERMINISTIC PLANNER-TIMEOUT RECOVERY. Continue from the live "
            "artifact and retained Worker memory; do not restart broad exploration. "
            f"{branch_policy} Resolve only the structured unresolved evidence, "
            "run focused verification, and leave a valid non-empty deliverable. "
            "Do not submit or return an empty/report-only result. "
            f"Objective: {state.objective or planner_agent.instruction}. "
            f"Unresolved: {'; '.join(unresolved[:8]) or 'derive from current checks'}."
        )[:2600]
        context = (
            "planner_timeout_fallback=1\n"
            f"remaining_steps={max(1, int(remaining_steps))}\n"
            f"{state.render()}"
        )[:4000]
        params: dict[str, Any] = {
            "task_instruction": task_instruction,
            "context": context,
            "read_only": False,
        }
        evidence_before = planner_agent._available_evidence_ids()

        shared = planner_agent.shared_lessons
        if shared is not None and hasattr(shared, "preflight_action"):
            patch = await inspect_repo_patch(delegate.env)
            directive = await shared.preflight_action(
                action="delegate_task",
                params={
                    **params,
                    "scope": list(state.changed_files),
                },
                plan={"objective": state.objective or planner_agent.instruction},
                repo_revision=patch.get("repo_revision"),
                artifact_fingerprint=patch.get("artifact_fingerprint"),
                budget_remaining=max(1, int(remaining_steps)),
                worker_step_limit=delegate.delegation_max_steps,
            )
            if directive.enforced and directive.action not in {
                DirectiveAction.APPROVE,
                DirectiveAction.CONTINUE_WORKER,
            }:
                return {
                    "action": "error",
                    "params": params,
                    "result": {
                        "error": "planner_timeout_fallback_blocked_by_gate",
                        "done": False,
                        "steps_taken": 0,
                        "gate_directive": directive.to_dict(),
                    },
                    "deterministic_fallback": True,
                }, "[planner_timeout_fallback_blocked]"
            params["_gate_directive"] = directive.to_dict()

        result = await delegate(**params)
        planner_agent.observe_external_delegate_result(
            result=result,
            params=params,
            evidence_before=evidence_before,
            verdict_reason=(
                "Planner timed out; replan from the deterministic recovery "
                "Worker's structured execution evidence."
            ),
        )
        return {
            "action": "delegate_task",
            "params": params,
            "result": result,
            "deterministic_fallback": True,
        }, "[planner_timeout_fallback]"

    def __init__(
        self,
        planner_model: str,
        implementer_model: str,
        max_attempts: int = 7,
        probe_max_steps: int = 10,
        delegation_max_steps: int = 15,
        protected_implementation_steps: int = 45,
        emergency_patch_steps: int = 15,
        require_source_patch_for_submit: bool = True,
        require_valid_patch_for_submit: bool = True,
        require_current_revision_verification_for_submit: bool = True,
        prompt_builder=None,
        trajectory_dir: Path | None = None,
        csv_summary_path: Path | None = None,
        task_token_budget: int = 1_000_000,
        thread_id: int = 0,
        branch_id: Optional[str] = None,
        worker_profile: Optional[str] = None,
        branch_manager: Any = None,
        plan_regulator: Optional[PlanRegulator] = None,
        n_threads: int = 1,
        shared_lessons: Any = None,
        write_csv: bool = True,
        step_timeout: Optional[float] = 120,
        step_timeout_retries: int = 1,
        exec_timeout: Optional[float] = None,
        wall_clock_deadline_perf: Optional[float] = None,
        grading_reserve_seconds: float = 120.0,
        note_verifier_mode: str = "deterministic",
        implementer_max_memory: int = 8,
        implementer_max_obs_chars: int = 2000,
        implementer_max_thinking_chars: int = 500,
        implementer_max_summary_chars: int = 4000,
        memory_summary_max_tokens: Optional[int] = 1200,
        implementer_max_tokens: Optional[int] = None,
        summarizer_model: str = None,
        shared_lessons_implementer_window_tokens: int = 1000,
        shared_lessons_planner_window_tokens: int = 2000,
        shared_lessons_render_mode: str = "full",
        planner_max_tokens: Optional[int] = 16_384,
        planner_reasoning_effort: Optional[str] = None,
        planner_step_timeout: Optional[float] = 600,
        planner_step_timeout_retries: int = 0,
        memory_compaction_mode: str = "deterministic",
        patch_ready_checkpoint_enabled: bool = True,
        patch_ready_auto_finish_after_steps: Optional[int] = 1,
        peer_patch_checkpoint_enabled: bool = False,
        implementer_fast_finish_prompt_enabled: bool = True,
        peer_patch_protocol_enabled: bool = False,
        patch_summary_timing_rule_enabled: bool = False,
        patch_summary_finish_handoff_enabled: bool = False,
        implementer_strategy_prompt_enabled: bool = False,
        prompt_cache_enabled: bool = False,
        prompt_cache_min_prefix_chars: int = 16000,
        persistent_worker_enabled: bool = True,
        gate_worker_continuation_enabled: bool = True,
        gate_worker_max_continuation_chunks: int = 1,
        implementer_max_commands_per_turn: int = 16,
    ):
        self.planner_model = planner_model
        self.implementer_model = str(implementer_model)
        self.step_timeout = step_timeout
        self.step_timeout_retries = max(0, int(step_timeout_retries))
        self.exec_timeout = exec_timeout
        self.wall_clock_deadline_perf = wall_clock_deadline_perf
        self.grading_reserve_seconds = float(grading_reserve_seconds)
        self.note_verifier_mode = str(note_verifier_mode or "deterministic").lower()
        self.implementer_max_memory = int(implementer_max_memory)
        self.implementer_max_obs_chars = int(implementer_max_obs_chars)
        self.implementer_max_thinking_chars = int(implementer_max_thinking_chars)
        self.implementer_max_summary_chars = int(implementer_max_summary_chars)
        self.memory_summary_max_tokens = memory_summary_max_tokens
        self.implementer_max_tokens = (
            max(1, int(implementer_max_tokens))
            if implementer_max_tokens is not None
            else None
        )
        self.summarizer_model = summarizer_model
        self.memory_compaction_mode = memory_compaction_mode
        self.patch_ready_checkpoint_enabled = bool(patch_ready_checkpoint_enabled)
        self.patch_ready_auto_finish_after_steps = (
            None
            if patch_ready_auto_finish_after_steps is None
            else max(0, int(patch_ready_auto_finish_after_steps))
        )
        self.peer_patch_checkpoint_enabled = bool(peer_patch_checkpoint_enabled)
        self.implementer_fast_finish_prompt_enabled = bool(implementer_fast_finish_prompt_enabled)
        self.peer_patch_protocol_enabled = bool(peer_patch_protocol_enabled)
        self.patch_summary_timing_rule_enabled = bool(patch_summary_timing_rule_enabled)
        self.patch_summary_finish_handoff_enabled = bool(patch_summary_finish_handoff_enabled)
        self.implementer_strategy_prompt_enabled = bool(implementer_strategy_prompt_enabled)
        self.prompt_cache_enabled = bool(prompt_cache_enabled)
        self.prompt_cache_min_prefix_chars = int(prompt_cache_min_prefix_chars)
        self.persistent_worker_enabled = bool(persistent_worker_enabled)
        self.gate_worker_continuation_enabled = bool(
            gate_worker_continuation_enabled
        )
        self.gate_worker_max_continuation_chunks = max(
            0, int(gate_worker_max_continuation_chunks)
        )
        self.implementer_max_commands_per_turn = max(
            1, int(implementer_max_commands_per_turn)
        )
        self.delegation_max_steps = max(1, int(delegation_max_steps))
        self.protected_implementation_steps = max(
            0, int(protected_implementation_steps)
        )
        self.emergency_patch_steps = max(0, int(emergency_patch_steps))
        self.require_source_patch_for_submit = bool(require_source_patch_for_submit)
        self.require_valid_patch_for_submit = bool(require_valid_patch_for_submit)
        self.require_current_revision_verification_for_submit = bool(
            require_current_revision_verification_for_submit
        )
        self.shared_lessons_implementer_window_tokens = int(shared_lessons_implementer_window_tokens)
        self.shared_lessons_planner_window_tokens = int(shared_lessons_planner_window_tokens)
        self.shared_lessons_render_mode = str(shared_lessons_render_mode or "full").lower()
        self.planner_max_tokens = planner_max_tokens
        self.planner_reasoning_effort = (
            str(planner_reasoning_effort).strip().lower()
            if planner_reasoning_effort is not None
            else None
        )
        self.planner_step_timeout = planner_step_timeout
        self.planner_step_timeout_retries = max(
            0, int(planner_step_timeout_retries)
        )
        self.max_attempts = max_attempts
        self.probe_max_steps = max(1, int(probe_max_steps))
        self.task_token_budget = task_token_budget
        self.prompt_builder = prompt_builder or SWEBenchPlannerPrompt
        self.trajectory_dir = Path(trajectory_dir) if trajectory_dir else None
        self.csv_summary_path = Path(csv_summary_path) if csv_summary_path else None
        self._csv_lock = asyncio.Lock()
        self.thread_id = int(thread_id)
        self.n_threads = int(n_threads)
        self.branch_id = branch_id or (
            "main"
            if self.n_threads <= 1
            else ("conservative" if self.thread_id == 0 else "exploratory")
        )
        self.worker_profile = str(
            worker_profile
            or (
                "standard"
                if self.n_threads <= 1
                else ("conservative" if self.thread_id == 0 else "exploratory")
            )
        ).lower()
        self.branch_manager = branch_manager
        self.plan_regulator = plan_regulator or PlanRegulator()
        self.shared_lessons = shared_lessons
        self.write_csv = bool(write_csv)

    async def run(self, agent, env: Environment) -> LevelResult:
        """Run PlannerAgent orchestration for SWE-bench."""
        env_info = env.get_basic_info()
        logger.info(f"[SWEBenchOrchestra] Starting task: {env_info.env_id}")

        _task_event_id = env_info.env_id if self.n_threads <= 1 else f"{env_info.env_id}#t{self.thread_id}"
        current_task_id.set(_task_event_id)

        # initialize per-task LLM latency accumulator + wall-clock anchor.
        import time as _time_mod
        task_latencies_ms: List[float] = []
        current_task_latencies_ms.set(task_latencies_ms)
        start_task_token_budget(self.task_token_budget)
        task_start_perf = _time_mod.perf_counter()
        setattr(env, "_solver_branch_steps_used", 0)
        setattr(env, "_solver_branch_delegate_count", 0)
        setattr(env, "_solver_branch_submit_count", 0)

        agent_stop_perf: Optional[float] = None
        if self.wall_clock_deadline_perf is not None:
            agent_stop_perf = self.wall_clock_deadline_perf - self.grading_reserve_seconds
            _executor0 = getattr(env, "_executor", None)
            if _executor0 is not None:
                _executor0.grading_deadline_perf = self.wall_clock_deadline_perf - 15.0
        start_task_work_deadline(agent_stop_perf)

        # Create PlannerAgent info
        planner_info = BasicInfo(
            env_id=env_info.env_id,
            instruction=env_info.instruction,
            action_space="",
            max_steps=self.max_attempts,
            meta_data=env_info.meta_data,
        )

        # One global Gate remains the single writer; each branch receives a
        # scoped port so Planner/Worker communication cannot leak accidentally.
        branch_gate = self.shared_lessons
        if branch_gate is not None and hasattr(branch_gate, "branch_port"):
            branch_gate = branch_gate.branch_port(self.branch_id)

        # Create PlannerAgent with tools
        logger.info(f"[SWEBenchOrchestra] Creating PlannerAgent with model={self.planner_model}")
        planner_llm_config = _planner_llm_config(
            LLMsConfig.default().get(self.planner_model),
            self.planner_reasoning_effort,
        )
        planner_llm = create_llm_instance(planner_llm_config, role="PlannerAgent")
        planner_llm.prompt_cache_enabled = self.prompt_cache_enabled
        planner_llm.prompt_cache_min_prefix_chars = self.prompt_cache_min_prefix_chars
        implementer_runner = SWEBenchImplementerRunner()
        if self.step_timeout is not None:
            implementer_runner.step_timeout = self.step_timeout
        implementer_runner.step_timeout_retries = self.step_timeout_retries
        if self.exec_timeout is not None:
            implementer_runner.exec_timeout = self.exec_timeout
        implementer_runner.patch_ready_checkpoint_enabled = self.patch_ready_checkpoint_enabled
        implementer_runner.patch_ready_auto_finish_after_steps = (
            self.patch_ready_auto_finish_after_steps
        )
        implementer_runner.patch_summary_finish_handoff_enabled = self.patch_summary_finish_handoff_enabled
        implementer_runner.agent_stop_perf = agent_stop_perf
        implementer_runner.note_verifier_mode = self.note_verifier_mode

        delegate = DelegateTaskTool(
            env=env,
            runner=implementer_runner,
            implementer_model=self.implementer_model,
            thread_id=self.thread_id,
            branch_id=self.branch_id,
            worker_profile=self.worker_profile,
            shared_lessons=branch_gate,
            implementer_max_memory=self.implementer_max_memory,
            implementer_max_obs_chars=self.implementer_max_obs_chars,
            implementer_max_thinking_chars=self.implementer_max_thinking_chars,
            implementer_max_summary_chars=self.implementer_max_summary_chars,
            memory_summary_max_tokens=self.memory_summary_max_tokens,
            implementer_max_tokens=self.implementer_max_tokens,
            summarizer_model=self.summarizer_model,
            shared_lessons_window_tokens=self.shared_lessons_implementer_window_tokens,  #
            shared_lessons_render_mode=self.shared_lessons_render_mode,
            memory_compaction_mode=self.memory_compaction_mode,  #
            peer_patch_checkpoint_enabled=self.peer_patch_checkpoint_enabled,
            implementer_fast_finish_prompt_enabled=self.implementer_fast_finish_prompt_enabled,
            peer_patch_protocol_enabled=self.peer_patch_protocol_enabled,
            patch_summary_timing_rule_enabled=self.patch_summary_timing_rule_enabled,
            implementer_strategy_prompt_enabled=self.implementer_strategy_prompt_enabled,
            prompt_cache_enabled=self.prompt_cache_enabled,
            prompt_cache_min_prefix_chars=self.prompt_cache_min_prefix_chars,
            persistent_worker_enabled=self.persistent_worker_enabled,
            gate_worker_continuation_enabled=(
                self.gate_worker_continuation_enabled
            ),
            gate_worker_max_continuation_chunks=(
                self.gate_worker_max_continuation_chunks
            ),
            implementer_max_commands_per_turn=self.implementer_max_commands_per_turn,
            delegation_max_steps=self.delegation_max_steps,
        )
        submit = SubmitTool(
            env=env,
            require_source_patch=self.require_source_patch_for_submit,
            require_valid_patch=self.require_valid_patch_for_submit,
            require_current_revision_verification=(
                self.require_current_revision_verification_for_submit
            ),
            evidence_provider=branch_gate,
            branch_id=self.branch_id,
        )

        planner_agent = PlannerAgent(
            llm=planner_llm,
            tools=[delegate, submit],
            prompt_builder=self.prompt_builder,
            max_attempts=self.max_attempts,
            probe_max_steps=self.probe_max_steps,
            thread_id=self.thread_id,
            branch_id=self.branch_id,
            plan_regulator=self.plan_regulator,
            branch_manager=self.branch_manager,
            n_threads=self.n_threads,
            shared_lessons=branch_gate,
            shared_lessons_window_tokens=self.shared_lessons_planner_window_tokens,  #
            shared_lessons_render_mode=self.shared_lessons_render_mode,
            planner_max_tokens=self.planner_max_tokens,
            prompt_cache_enabled=self.prompt_cache_enabled,
            prompt_cache_min_prefix_chars=self.prompt_cache_min_prefix_chars,
            step_timeout=self.planner_step_timeout,
            step_timeout_retries=self.planner_step_timeout_retries,
            mode_spec=SWEBENCH_GLOBAL_MODE,
            require_current_revision_verification=(
                self.require_current_revision_verification_for_submit
            ),
        )
        planner_agent.reset(planner_info)

        # Orchestration loop
        branch_step_budget = max(0, int(env_info.max_steps))
        active_branch_step_budget = branch_step_budget
        implementation_phase_start = max(
            0,
            branch_step_budget
            - min(branch_step_budget, self.protected_implementation_steps),
        )
        implementation_phase_announced = False
        emergency_patch_extension_granted = False
        history = []
        total_reward = 0.0
        total_implementer_cost = 0.0
        total_implementer_steps = 0
        delegate_count = 0
        submit_count = 0
        error_count = 0
        done = False
        level_result = None
        exception_occurred = None
        forced_cap = False
        forced_submit = False
        force_submit_reason = "max_attempts_exhausted"
        attempt_idx = 0
        planner_timeout_fallback_used = False
        last_delegate_result: dict[str, Any] = {}

        try:
            # One extra Planner turn is reserved exclusively for the bounded
            # patch-only extension.  It is activated only if the normal
            # Planner-attempt ceiling is reached with an empty worktree; this
            # prevents several short Worker handoffs from bypassing the patch
            # requirement before the branch step budget is consumed.
            while attempt_idx < self.max_attempts + 1:
                if attempt_idx >= self.max_attempts:
                    patch = await inspect_repo_patch(env)
                    live_tokens = get_task_token_usage()["total_tokens"]
                    extension_allowed = self._can_grant_patch_extension(
                        require_source_patch=self.require_source_patch_for_submit,
                        patch_state=str(patch.get("patch_state", "unknown")),
                        already_granted=emergency_patch_extension_granted,
                        emergency_patch_steps=self.emergency_patch_steps,
                        before_work_deadline=(
                            agent_stop_perf is None
                            or _time_mod.perf_counter() < agent_stop_perf
                        ),
                        task_token_budget=self.task_token_budget,
                        live_tokens=live_tokens,
                    )
                    if not extension_allowed:
                        break
                    emergency_patch_extension_granted = True
                    active_branch_step_budget += self.emergency_patch_steps
                    remaining_branch_steps = self._apply_branch_step_budget(
                        env,
                        limit=active_branch_step_budget,
                        used=total_implementer_steps,
                    )
                    planner_agent.max_attempts = self.max_attempts + 1
                    planner_agent.plan_state.enter_implementation_phase(
                        patch_required=True,
                        remaining_steps=min(
                            self.emergency_patch_steps,
                            remaining_branch_steps,
                        ),
                        emergency=True,
                    )
                    logger.warning(
                        f"[SWEBenchOrchestra] [{self.branch_id}] normal Planner "
                        "attempts ended with no source patch; granting one bounded "
                        f"{self.emergency_patch_steps}-step patch-only delegation"
                    )

                remaining_branch_steps = self._apply_branch_step_budget(
                    env,
                    limit=active_branch_step_budget,
                    used=total_implementer_steps,
                )
                if remaining_branch_steps <= 0:
                    claimed_steps = 0
                    if (
                        branch_gate is not None
                        and hasattr(branch_gate, "claim_portfolio_budget")
                    ):
                        claimed_steps = await branch_gate.claim_portfolio_budget(
                            self.delegation_max_steps
                        )
                    if claimed_steps > 0:
                        active_branch_step_budget += claimed_steps
                        remaining_branch_steps = self._apply_branch_step_budget(
                            env,
                            limit=active_branch_step_budget,
                            used=total_implementer_steps,
                        )
                        logger.info(
                            f"[SWEBenchOrchestra] [{self.branch_id}] claimed "
                            f"{claimed_steps} peer-released portfolio step(s)"
                        )
                        continue
                    patch = await inspect_repo_patch(env)
                    live_tokens = get_task_token_usage()["total_tokens"]
                    extension_allowed = self._can_grant_patch_extension(
                        require_source_patch=self.require_source_patch_for_submit,
                        patch_state=str(patch.get("patch_state", "unknown")),
                        already_granted=emergency_patch_extension_granted,
                        emergency_patch_steps=self.emergency_patch_steps,
                        before_work_deadline=(
                            agent_stop_perf is None
                            or _time_mod.perf_counter() < agent_stop_perf
                        ),
                        task_token_budget=self.task_token_budget,
                        live_tokens=live_tokens,
                    )
                    if extension_allowed:
                        emergency_patch_extension_granted = True
                        active_branch_step_budget += self.emergency_patch_steps
                        remaining_branch_steps = self._apply_branch_step_budget(
                            env,
                            limit=active_branch_step_budget,
                            used=total_implementer_steps,
                        )
                        planner_agent.max_attempts = max(
                            planner_agent.max_attempts,
                            attempt_idx + 1,
                        )
                        planner_agent.plan_state.enter_implementation_phase(
                            patch_required=True,
                            remaining_steps=remaining_branch_steps,
                            emergency=True,
                        )
                        logger.warning(
                            f"[SWEBenchOrchestra] [{self.branch_id}] granting one "
                            f"{self.emergency_patch_steps}-step patch-only extension"
                        )
                    else:
                        logger.info(
                            f"[SWEBenchOrchestra] [{self.branch_id}] exhausted its "
                            f"independent {active_branch_step_budget}-step budget; "
                            "ending agent work without affecting its peer"
                        )
                        force_submit_reason = "branch_step_budget_exhausted"
                        break

                if (
                    total_implementer_steps >= implementation_phase_start
                    and not implementation_phase_announced
                ):
                    patch = await inspect_repo_patch(env)
                    planner_agent.plan_state.enter_implementation_phase(
                        patch_required=patch.get("patch_state") == "none",
                        remaining_steps=remaining_branch_steps,
                    )
                    implementation_phase_announced = True
                    logger.info(
                        f"[SWEBenchOrchestra] [{self.branch_id}] entering protected "
                        f"implementation phase with {remaining_branch_steps} step(s) remaining"
                    )
                setattr(env, "_solver_branch_steps_remaining", remaining_branch_steps)
                if agent_stop_perf is not None and _time_mod.perf_counter() >= agent_stop_perf:
                    logger.warning(
                        f"[SWEBenchOrchestra] wall-clock reserve reached "
                        f"(~{self.grading_reserve_seconds:.0f}s before cap); stopping agent work "
                        f"and force-submitting so the official grade fits in budget"
                    )
                    force_submit_reason = "grading_reserve_reached"
                    break
                # Context-local accounting includes Planner, Implementer and
                # Summarizer calls for this branch, including the active
                # delegation chain.
                _live_tokens = get_task_token_usage()["total_tokens"]

                if self.task_token_budget and _live_tokens >= self.task_token_budget:
                    logger.warning(
                        f"[SWEBenchOrchestra] Token budget exhausted "
                        f"({_live_tokens:,}/{self.task_token_budget:,}); ending agent work"
                    )
                    force_submit_reason = "task_token_budget_exhausted"
                    break

                attempt_idx += 1
                logger.info(
                    f"[SWEBenchOrchestra] PlannerAgent attempt {attempt_idx}/{self.max_attempts} "
                    f"(tokens={_live_tokens:,}/{self.task_token_budget:,})"
                )

                planner_timeouts_before = planner_agent.timeout_error_count
                try:
                    action, resp = await planner_agent.step(None, history)
                except Exception as step_error:
                    timeout_delta = max(
                        0,
                        planner_agent.timeout_error_count
                        - planner_timeouts_before,
                    )
                    error_count += timeout_delta
                    logger.error(
                        f"[SWEBenchOrchestra] PlannerAgent.step() FAILED: {step_error}",
                        exc_info=True,
                    )
                    if not isinstance(step_error, PlannerStepTimeoutExhausted):
                        error_count += 1
                    force_submit_reason = (
                        "planner_step_timeout"
                        if isinstance(step_error, PlannerStepTimeoutExhausted)
                        else "planner_step_error"
                    )
                    if (
                        isinstance(step_error, PlannerStepTimeoutExhausted)
                        and not planner_timeout_fallback_used
                        and remaining_branch_steps > 0
                    ):
                        planner_timeout_fallback_used = True
                        logger.warning(
                            "[SWEBenchOrchestra] Planner timeout: handing one "
                            "bounded recovery turn to the retained Worker"
                        )
                        action, resp = await self._planner_timeout_fallback(
                            planner_agent,
                            delegate,
                            remaining_steps=remaining_branch_steps,
                        )
                    else:
                        logger.error(
                            "[SWEBenchOrchestra] deterministic Planner fallback "
                            "unavailable or already used; force-submitting current state"
                        )
                        break
                else:
                    error_count += max(
                        0,
                        planner_agent.timeout_error_count
                        - planner_timeouts_before,
                    )

                action_name = action.get("action")
                result = action.get("result", {})
                reward = result.get("reward", 0.0)
                step_done = result.get("done", False)
                is_submit = action_name == "submit"

                if action_name == "delegate_task":
                    last_delegate_result = result
                    delegate_count += 1
                    total_implementer_cost += result.get("cost", 0.0)
                    error_count += max(0, int(result.get("error_count", 0) or 0))
                    # The next DelegateTaskTool invocation was clamped to
                    # remaining_branch_steps above. Clamp accounting as a
                    # defensive invariant in case a custom runner over-reports.
                    charged_steps = min(
                        remaining_branch_steps,
                        max(0, int(result.get("steps_taken", 0) or 0)),
                    )
                    total_implementer_steps += charged_steps
                    result["steps_taken"] = charged_steps
                    result["branch_steps_remaining"] = max(
                        0, active_branch_step_budget - total_implementer_steps
                    )
                    execution_evidence = result.get("execution_evidence")
                    if isinstance(execution_evidence, dict):
                        execution_evidence["branch_steps_remaining"] = result[
                            "branch_steps_remaining"
                        ]
                        released_steps = max(
                            0,
                            int(
                                execution_evidence.get(
                                    "portfolio_budget_released", 0
                                )
                                or 0
                            ),
                        )
                        if released_steps:
                            active_branch_step_budget = max(
                                total_implementer_steps,
                                active_branch_step_budget - released_steps,
                            )
                elif is_submit:
                    submit_count += 1
                else:
                    error_count += 1

                history.append(StepRecord(
                    observation={},
                    action=action,
                    reward=reward,
                    raw_response=resp,
                    done=step_done,
                    info=result,
                ))

                if (
                    action_name == "delegate_task"
                    and self._structured_submission_candidate(result)
                ):
                    # Without an LLM reviewer, retain the legacy strict-ready
                    # behavior.  Relaxed coverage candidates are only promoted
                    # by an explicit semantic Gate judgment.
                    auto_submit_allowed = self._structured_completion_ready(result)
                    submit_judgment = None
                    judge_submission = getattr(
                        branch_gate, "judge_submission", None
                    )
                    if callable(judge_submission):
                        patch = await inspect_repo_patch(env)
                        submit_judgment = await judge_submission(
                            current_task=env_info.instruction,
                            patch=patch,
                            finish_result=dict(
                                result.get("finish_result") or {}
                            ),
                            execution_evidence=dict(
                                result.get("execution_evidence") or {}
                            ),
                        )
                        if submit_judgment is not None:
                            judgment_payload = submit_judgment.to_dict()
                            result["gate_submit_judgment"] = judgment_payload
                            auto_submit_allowed = (
                                submit_judgment.decision == "SUBMIT"
                            )
                            if not auto_submit_allowed:
                                reason = (
                                    "LLM Gate withheld automatic submission: "
                                    f"{submit_judgment.decision}: "
                                    f"{submit_judgment.reason}"
                                )
                                planner_agent.plan_state.reject(reason=reason)
                                logger.info(f"[SWEBenchOrchestra] {reason}")

                    if auto_submit_allowed:
                        logger.info(
                            "[SWEBenchOrchestra] verified submission candidate passed "
                            "semantic Gate review; submitting without "
                            "another Planner LLM turn"
                        )
                        if submit_judgment is not None:
                            authorize = getattr(
                                submit, "authorize_semantic_gate_once", None
                            )
                            if callable(authorize):
                                authorize(submit_judgment)
                        submit_count += 1
                        total_reward, submit_failed, terminal = (
                            await self._submit_ready_and_record(submit, history)
                        )
                        error_count += int(submit_failed)
                        if terminal:
                            done = True
                            break

                if is_submit:
                    total_reward = reward

                if step_done and is_submit:
                    done = True
                    break

            if not done:
                patch = await inspect_repo_patch(env)
                if (
                    self.require_source_patch_for_submit
                    and patch.get("patch_state") == "none"
                ):
                    logger.warning(
                        f"[SWEBenchOrchestra] {force_submit_reason}; no source patch "
                        "exists, recording no_patch_exhausted without official grading"
                    )
                    history.append(StepRecord(
                        observation={},
                        action={
                            "action": "no_patch_exhausted",
                            "params": {"reason": force_submit_reason},
                            "execution_evidence": patch,
                        },
                        reward=0.0,
                        raw_response="[no_patch_exhausted]",
                        done=True,
                        info={
                            "success": False,
                            "reward": 0.0,
                            "done": True,
                            "error": "no_patch_exhausted",
                            "execution_evidence": patch,
                        },
                    ))
                    total_reward = 0.0
                else:
                    terminal_submit_succeeded = False
                    judge_submission = getattr(
                        branch_gate, "judge_submission", None
                    )
                    if callable(judge_submission) and patch.get("patch_valid"):
                        terminal_judgment = await judge_submission(
                            current_task=env_info.instruction,
                            patch=patch,
                            finish_result=dict(
                                last_delegate_result.get("finish_result") or {}
                            ),
                            execution_evidence=dict(
                                last_delegate_result.get("execution_evidence") or {}
                            ),
                        )
                        if terminal_judgment is not None:
                            last_delegate_result["gate_submit_judgment"] = (
                                terminal_judgment.to_dict()
                            )
                            logger.info(
                                "[SWEBenchOrchestra] terminal LLM Gate judgment: "
                                f"{terminal_judgment.decision}: "
                                f"{terminal_judgment.reason}"
                            )
                            if terminal_judgment.decision == "SUBMIT":
                                submit_count += 1
                                total_reward, submit_failed, terminal = (
                                    await self._submit_ready_and_record(
                                        submit,
                                        history,
                                        reason=f"terminal_gate_submit:{force_submit_reason}",
                                    )
                                )
                                error_count += int(submit_failed)
                                terminal_submit_succeeded = terminal

                    if not terminal_submit_succeeded:
                        logger.warning(
                            f"[SWEBenchOrchestra] {force_submit_reason}; "
                            "force-submitting non-empty partial state for terminal grading"
                        )
                        forced_submit = True
                        submit_count += 1
                        total_reward, submit_failed = await self._submit_and_record(
                            submit,
                            history,
                            reason=force_submit_reason,
                        )
                        error_count += int(submit_failed)
                done = True

        except asyncio.CancelledError:
            logger.warning("[SWEBenchOrchestra] CancelledError received (likely wall-clock cap); forced_cap=True")
            forced_cap = True
            raise

        except Exception as e:
            logger.error(f"[SWEBenchOrchestra] Exception: {e}", exc_info=True)
            exception_occurred = e

        finally:
            # Cleanup
            if hasattr(env, 'close'):
                try:
                    await env.close()
                except Exception as e:
                    logger.error(f"[SWEBenchOrchestra] Cleanup error: {e}")

            try:
                usage = planner_agent.llm.get_usage_summary() if planner_agent else {}
                planner_cost = usage.get("total_cost", 0.0)
                planner_length_errors = int(
                    usage.get("length_exhaustion_count", 0) or 0
                )
                total_cost = planner_cost + total_implementer_cost
                task_token_usage = get_task_token_usage()

                wall_clock_seconds = _time_mod.perf_counter() - task_start_perf
                active_llm_time_seconds = sum(task_latencies_ms) / 1000.0
                observed_implementer_steps = min(
                    active_branch_step_budget,
                    max(
                        total_implementer_steps,
                        int(
                            getattr(
                                env,
                                "_solver_branch_steps_used",
                                total_implementer_steps,
                            )
                            or 0
                        ),
                    ),
                )
                observed_delegate_count = max(
                    delegate_count,
                    int(
                        getattr(
                            env,
                            "_solver_branch_delegate_count",
                            delegate_count,
                        )
                        or 0
                    ),
                )
                observed_submit_count = max(
                    submit_count,
                    int(
                        getattr(
                            env,
                            "_solver_branch_submit_count",
                            submit_count,
                        )
                        or 0
                    ),
                )

                level_result = LevelResult(
                    model=usage.get("model", self.planner_model),
                    total_reward=total_reward,
                    steps=max(len(history), attempt_idx),
                    done=done,
                    trace=history,
                    cost=total_cost,
                    input_tokens=task_token_usage["input_tokens"],
                    output_tokens=task_token_usage["output_tokens"],
                    delegate_count=observed_delegate_count,
                    submit_count=observed_submit_count,
                    error_count=error_count + planner_length_errors,
                    implementer_steps_total=observed_implementer_steps,
                    forced_cap=forced_cap,
                    forced_submit=forced_submit,
                    wall_clock_seconds=wall_clock_seconds,
                    active_llm_time_seconds=active_llm_time_seconds,
                )

                if self.trajectory_dir:
                    self._save_trajectory(env_info, level_result, history)

                if self.csv_summary_path and self.write_csv:
                    await self._save_csv(env_info.env_id, level_result)

            except Exception as save_error:
                logger.error(f"[SWEBenchOrchestra] Save error: {save_error}")

        if exception_occurred:
            raise exception_occurred

        return level_result

    def _save_trajectory(self, info: BasicInfo, result: LevelResult,
                         history: List[StepRecord]) -> None:
        """Save the per-thread trajectory JSON.

        Pass `thread_id` so parallel solver threads on the same task don't
        overwrite each other's file. n_threads==1 keeps the legacy filename
        (thread_id=None).
        """
        save_trajectory(
            trajectory_dir=self.trajectory_dir,
            info=info,
            result=result,
            history=history,
            planner_model=self.planner_model,
            implementer_model=self.implementer_model,
            thread_id=self.thread_id if self.n_threads > 1 else None,
        )

    async def _save_csv(self, task_id: str, result: LevelResult) -> None:
        """Delegate to src.results.save_csv_row ()."""
        await save_csv_row(
            csv_path=self.csv_summary_path,
            lock=self._csv_lock,
            task_id=task_id,
            result=result,
        )
