# Adapted from FoundationAgents/AOrchestra:
# https://github.com/FoundationAgents/AOrchestra
#
# Copyright notice and license of the original project are retained
# in accordance with the Apache License, Version 2.0.
# This file includes modifications for the current project.

"""DelegateTaskTool - Unified task delegation tool"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Mapping, Optional

from pydantic import Field, PrivateAttr

from base.agent.base_action import BaseAction
from base.agent.memory import Memory
from base.engine.async_llm import LLMsConfig, create_llm_instance
from base.engine.logs import logger
from src.memory_compactor import extract_structured_summary
from src.gate.control import DirectiveAction
from src.tools.trace_formatter import create_swebench_formatter
from src.repo_state import capture_repo_checkpoint, restore_repo_checkpoint

def _make_serializable(obj: Any) -> Any:
    """Recursively convert an object to JSON-serializable format."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _make_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]

    return str(obj)

class DelegateTaskTool(BaseAction):
    """SWE-bench task delegation tool.

    ImplementerAgent runs on the single model fixed by the framework config;
    PlannerAgent does not choose a model per delegation.
    """

    name: str = "delegate_task"
    description: str = "Delegate task to Worker that edits and self-tests"
    parameters: Dict[str, Any] = Field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "task_instruction": {"type": "string", "description": "Task for ImplementerAgent"},
            "context": {"type": "string", "description": "Additional context/hints"},
            "read_only": {"type": "boolean", "description": "Disable repository writes for a probe"},
        },
        "required": ["task_instruction"]
    })

    env: Any = Field(default=None, exclude=True)
    runner: Any = Field(default=None, exclude=True)
    implementer_model: str = Field(default="")  # pinned ImplementerAgent model

    thread_id: int = Field(default=0)
    branch_id: str = Field(default="conservative")
    worker_profile: str = Field(default="standard")
    shared_lessons: Any = Field(default=None, exclude=True)

    implementer_max_memory: int = Field(default=8)
    implementer_max_obs_chars: int = Field(default=2000)
    implementer_max_thinking_chars: int = Field(default=500)
    implementer_max_summary_chars: int = Field(default=4000)
    memory_summary_max_tokens: Optional[int] = Field(default=1200)
    implementer_max_tokens: Optional[int] = Field(default=None)
    summarizer_model: Optional[str] = Field(default=None)
    shared_lessons_window_tokens: int = Field(default=1000)
    shared_lessons_render_mode: str = Field(default="full")
    peer_patch_checkpoint_enabled: bool = Field(default=False)
    implementer_fast_finish_prompt_enabled: bool = Field(default=True)
    peer_patch_protocol_enabled: bool = Field(default=False)
    patch_summary_timing_rule_enabled: bool = Field(default=False)
    implementer_strategy_prompt_enabled: bool = Field(default=False)
    prompt_cache_enabled: bool = Field(default=False)
    prompt_cache_min_prefix_chars: int = Field(default=16000)
    persistent_worker_enabled: bool = Field(default=True)
    implementer_max_commands_per_turn: int = Field(default=16)
    delegation_max_steps: int = Field(default=15)
    gate_worker_continuation_enabled: bool = Field(default=True)
    gate_worker_max_continuation_chunks: int = Field(default=1)
    # Memory compaction mode:
    # "llm"           — LLM prose summarizer (uses `summarizer_model`).
    # "deterministic" — zero-LLM structured extractor (memory_compactor).
    memory_compaction_mode: str = Field(default="deterministic")

    _trace_formatter: Any = PrivateAttr(default=None)
    _delegation_seq: int = PrivateAttr(default=0)
    _persistent_agent: Any = PrivateAttr(default=None)

    class Config:
        arbitrary_types_allowed = True

    def __init__(
        self,
        env,
        runner,
        implementer_model: str,
        thread_id: int = 0,
        branch_id: str = "conservative",
        worker_profile: str = "standard",
        shared_lessons: Any = None,
        implementer_max_memory: int = 8,
        implementer_max_obs_chars: int = 2000,
        implementer_max_thinking_chars: int = 500,
        implementer_max_summary_chars: int = 4000,
        memory_summary_max_tokens: Optional[int] = 1200,
        implementer_max_tokens: Optional[int] = None,
        summarizer_model: str = None,
        shared_lessons_window_tokens: int = 1000,
        shared_lessons_render_mode: str = "full",
        memory_compaction_mode: str = "deterministic",
        peer_patch_checkpoint_enabled: bool = False,
        implementer_fast_finish_prompt_enabled: bool = True,
        peer_patch_protocol_enabled: bool = False,
        patch_summary_timing_rule_enabled: bool = False,
        implementer_strategy_prompt_enabled: bool = False,
        prompt_cache_enabled: bool = False,
        prompt_cache_min_prefix_chars: int = 16000,
        persistent_worker_enabled: bool = True,
        implementer_max_commands_per_turn: int = 16,
        delegation_max_steps: int = 15,
        gate_worker_continuation_enabled: bool = True,
        gate_worker_max_continuation_chunks: int = 1,
    ):
        super().__init__()
        self.env = env
        self.runner = runner
        self.implementer_model = str(implementer_model)
        self.thread_id = int(thread_id)
        self.branch_id = str(branch_id)
        self.worker_profile = str(worker_profile or "standard").lower()
        self.shared_lessons = shared_lessons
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
        self.shared_lessons_window_tokens = int(shared_lessons_window_tokens)
        self.shared_lessons_render_mode = str(shared_lessons_render_mode or "full").lower()
        self.peer_patch_checkpoint_enabled = bool(peer_patch_checkpoint_enabled)
        self.implementer_fast_finish_prompt_enabled = bool(implementer_fast_finish_prompt_enabled)
        self.peer_patch_protocol_enabled = bool(peer_patch_protocol_enabled)
        self.patch_summary_timing_rule_enabled = bool(patch_summary_timing_rule_enabled)
        self.implementer_strategy_prompt_enabled = bool(implementer_strategy_prompt_enabled)
        self.prompt_cache_enabled = bool(prompt_cache_enabled)
        self.prompt_cache_min_prefix_chars = int(prompt_cache_min_prefix_chars)
        self.persistent_worker_enabled = bool(persistent_worker_enabled)
        self.implementer_max_commands_per_turn = max(
            1, int(implementer_max_commands_per_turn)
        )
        self.delegation_max_steps = max(1, int(delegation_max_steps))
        self.gate_worker_continuation_enabled = bool(
            gate_worker_continuation_enabled
        )
        self.gate_worker_max_continuation_chunks = max(
            0, int(gate_worker_max_continuation_chunks)
        )
        mode = str(memory_compaction_mode or "deterministic").lower()
        if mode not in ("llm", "deterministic"):
            logger.warning(
                f"[DelegateTool] unknown memory_compaction_mode={memory_compaction_mode!r}; "
                f"falling back to 'deterministic'"
            )
            mode = "deterministic"
        self.memory_compaction_mode = mode
        self._trace_formatter = create_swebench_formatter()

        self.parameters = {
            "type": "object",
            "properties": {
                "task_instruction": {"type": "string", "description": "Task for ImplementerAgent"},
                "context": {"type": "string", "description": "Additional context/hints"},
                "read_only": {"type": "boolean", "description": "Disable repository writes for a probe"},
            },
            "required": ["task_instruction"]
        }

    async def __call__(
        self,
        task_instruction: str,
        context: str = "",
        read_only: bool = False,
        max_steps: Optional[int] = None,
        _gate_directive: Optional[Mapping[str, Any]] = None,
        **_extra,
    ) -> Dict:
        """Execute delegated task

        Args:
            task_instruction: Task description for ImplementerAgent to execute
            context: Additional context information
        Returns:
            Dictionary containing execution results
        """
        real_model = self.implementer_model
        if not real_model:
            return {"error": "implementer_model is required", "steps_taken": 0, "done": False}
        setattr(
            self.env,
            "_solver_branch_delegate_count",
            int(getattr(self.env, "_solver_branch_delegate_count", 0) or 0) + 1,
        )

        original_question = getattr(self.env, 'instruction', '') or ''

        self._delegation_seq += 1
        delegation_id = self._delegation_seq
        max_steps_override: Optional[int] = None
        if max_steps is not None:
            try:
                max_steps_override = max(1, int(max_steps))
            except Exception:
                max_steps_override = None

        # The framework owns both caps. Model-supplied implementation limits
        # cannot enlarge a delegation; read-only probes may request a smaller cap.
        effective_max_steps = (
            max_steps_override if read_only and max_steps_override is not None
            else self.delegation_max_steps
        )

        resume_agent = bool(
            self.persistent_worker_enabled and self._persistent_agent is not None
        )
        if resume_agent:
            implementer_agent = self._persistent_agent
            implementer_agent.task_instruction = task_instruction
            implementer_agent.current_instruction = task_instruction
            implementer_agent.context = context
            implementer_agent.delegation_id = delegation_id
            logger.info(
                f"[DelegateTool] Resuming persistent Worker model={real_model}, "
                f"delegation_id={delegation_id}"
            )
        else:
            logger.info(
                f"[DelegateTool] Creating ImplementerAgent with model={real_model}"
            )
            llm = create_llm_instance(LLMsConfig.default().get(real_model), role="ImplementerAgent")
            llm.prompt_cache_enabled = self.prompt_cache_enabled
            llm.prompt_cache_min_prefix_chars = self.prompt_cache_min_prefix_chars
            summarizer_llm = None
            if self.memory_compaction_mode == "llm" and self.summarizer_model:
                try:
                    summarizer_llm = create_llm_instance(
                        LLMsConfig.default().get(self.summarizer_model), role="Summarizer")
                except Exception as e:
                    logger.warning(
                        f"[DelegateTool] summarizer_model={self.summarizer_model!r} unavailable "
                        f"({e}); using worker model for memory compression")

            from src.agents.swebench_implementer_agent import SWEBenchImplementerAgent
            implementer_agent = SWEBenchImplementerAgent(
                llm=llm,
                task_instruction=task_instruction,
                context=context,
                original_question=original_question,
                memory=Memory(llm=llm, max_memory=self.implementer_max_memory,
                              max_obs_chars=self.implementer_max_obs_chars,
                              max_thinking_chars=self.implementer_max_thinking_chars,
                              max_summary_chars=self.implementer_max_summary_chars,
                              summary_max_tokens=self.memory_summary_max_tokens,
                              summarizer_llm=summarizer_llm,
                              record_compactor=(
                                  extract_structured_summary
                                  if self.memory_compaction_mode == "deterministic"
                                  else None
                              )),
                thread_id=self.thread_id,
                branch_id=self.branch_id,
                worker_profile=self.worker_profile,
                delegation_id=delegation_id,
                shared_lessons=self.shared_lessons,
                shared_lessons_window_tokens=self.shared_lessons_window_tokens,
                shared_lessons_render_mode=self.shared_lessons_render_mode,
                peer_patch_checkpoint_enabled=self.peer_patch_checkpoint_enabled,
                implementer_fast_finish_prompt_enabled=self.implementer_fast_finish_prompt_enabled,
                peer_patch_protocol_enabled=self.peer_patch_protocol_enabled,
                patch_summary_timing_rule_enabled=self.patch_summary_timing_rule_enabled,
                implementer_strategy_prompt_enabled=self.implementer_strategy_prompt_enabled,
                prompt_cache_static_layout=self.prompt_cache_enabled,
                prompt_cache_min_prefix_chars=self.prompt_cache_min_prefix_chars,
                max_commands_per_turn=self.implementer_max_commands_per_turn,
                implementer_max_tokens=self.implementer_max_tokens,
            )
            if self.persistent_worker_enabled:
                self._persistent_agent = implementer_agent

        original_instruction = getattr(self.env, 'instruction', None)
        aci_manager = getattr(self.env, "_aci_manager", None)
        original_read_only = getattr(aci_manager, "read_only", False)
        original_config_max_steps = None
        branch_step_allowance = effective_max_steps
        if hasattr(self.env, "config"):
            original_config_max_steps = getattr(self.env.config, "max_steps", None)
        if hasattr(self.env, 'instruction'):
            self.env.instruction = task_instruction
        if aci_manager is not None:
            aci_manager.read_only = bool(read_only)
        if hasattr(self.env, "config"):
            remaining_steps = int(getattr(self.env.config, "max_steps", 1) or 1)
            branch_step_allowance = max(1, remaining_steps)
            self.env.config.max_steps = min(
                int(self.env.config.max_steps),
                max(1, min(effective_max_steps, remaining_steps)),
            )
        applied_step_allowance = int(
            getattr(getattr(self.env, "config", None), "max_steps", effective_max_steps)
            or effective_max_steps
        )

        try:
            logger.info(
                f"[DelegateTool] delegation_id={delegation_id} applying "
                f"max_steps={effective_max_steps} read_only={bool(read_only)}"
            )
            run_results = []
            continuation_directives = []
            branch_remaining = max(1, int(branch_step_allowance))
            chunk_remaining = max(1, applied_step_allowance)
            chunk_steps_used = 0
            continuation_chunks_used = 0
            resume_current = resume_agent
            while branch_remaining > 0 and chunk_remaining > 0:
                if hasattr(self.env, "config"):
                    self.env.config.max_steps = min(
                        chunk_remaining,
                        branch_remaining,
                    )
                current = await self.runner.run(
                    implementer_agent,
                    self.env,
                    resume_agent=resume_current,
                )
                run_results.append(current)
                used = max(
                    0,
                    int(
                        current.steps
                        if getattr(current, "implementer_steps_total", None) is None
                        else current.implementer_steps_total
                    ),
                )
                branch_remaining = max(0, branch_remaining - used)
                chunk_remaining = max(0, chunk_remaining - used)
                chunk_steps_used += used

                shared = self.shared_lessons
                if (
                    read_only
                    or not self.gate_worker_continuation_enabled
                    or str(getattr(shared, "control_mode", "off")) != "enforce"
                    or not hasattr(shared, "observe_control_result")
                    or used <= 0
                ):
                    break

                current_finish = None
                if current.trace:
                    last = current.trace[-1]
                    if last.info.get("finished") and last.info.get("finish_result"):
                        current_finish = last.info["finish_result"]
                current_execution = dict(
                    getattr(current, "execution_evidence", {}) or {}
                )
                current_artifact = str(
                    current_execution.get("artifact_fingerprint")
                    or current_execution.get("repo_revision")
                    or ""
                )
                if (
                    current_artifact
                    and current_execution.get("patch_state") == "nonempty"
                    and bool(current_execution.get("patch_valid", True))
                ):
                    checkpoint = await capture_repo_checkpoint(
                        self.env,
                        branch_id=self.branch_id,
                        artifact_fingerprint=current_artifact,
                    )
                    current_execution["artifact_checkpoint"] = checkpoint
                    current.execution_evidence = current_execution
                directive = await shared.observe_control_result(
                    action="delegate_task",
                    params={"task_instruction": task_instruction, "context": context},
                    result={
                        "steps_taken": used,
                        "finish_result": current_finish,
                        "execution_evidence": _make_serializable(
                            current_execution
                        ),
                        "error": None,
                    },
                    directive=_gate_directive,
                    budget_remaining=branch_remaining,
                    worker_step_limit=effective_max_steps,
                    worker_steps_used=chunk_steps_used,
                    continuation_chunks_used=continuation_chunks_used,
                    continuation_chunk_limit=(
                        self.gate_worker_max_continuation_chunks
                    ),
                )
                continuation_directives.append(directive.to_dict())
                if (
                    "peer_quality_leads" in directive.reason_codes
                    and branch_remaining > 0
                    and hasattr(shared, "release_portfolio_budget")
                ):
                    released = await shared.release_portfolio_budget(
                        branch_remaining
                    )
                    current_execution["portfolio_budget_released"] = released
                    current.execution_evidence = current_execution
                preferred_artifact = str(
                    directive.preferred_artifact_fingerprint or ""
                )
                if (
                    preferred_artifact
                    and preferred_artifact != current_artifact
                    and "restore_best_artifact" in directive.reason_codes
                ):
                    restore = await restore_repo_checkpoint(
                        self.env,
                        branch_id=self.branch_id,
                        artifact_fingerprint=preferred_artifact,
                    )
                    current_execution["artifact_restore"] = restore
                    if restore.get("restored"):
                        current_execution["discarded_artifact_fingerprint"] = (
                            current_artifact
                        )
                        current_execution["restored_artifact_fingerprint"] = (
                            preferred_artifact
                        )
                    else:
                        logger.warning(
                            "[DelegateTool] best-artifact restore failed safely: "
                            f"{restore.get('error', 'unknown error')}"
                        )
                    current.execution_evidence = current_execution
                if directive.action != DirectiveAction.CONTINUE_WORKER:
                    break
                if chunk_remaining <= 0:
                    continuation_chunks_used += 1
                    chunk_remaining = min(
                        effective_max_steps,
                        branch_remaining,
                        max(1, int(directive.delegation_step_allowance or 0)),
                    )
                    chunk_steps_used = 0
                    setattr(
                        self.env,
                        "_solver_branch_delegate_count",
                        int(
                            getattr(
                                self.env,
                                "_solver_branch_delegate_count",
                                0,
                            )
                            or 0
                        )
                        + 1,
                    )
                implementer_agent.context = (
                    f"{context}\n\n{directive.render()}\n"
                    "Continue the same intent from retained memory. Do not repeat "
                    "completed inspection or verification."
                ).strip()
                resume_current = True

            result = run_results[-1]
            if len(run_results) > 1:
                result.trace = [
                    step for item in run_results for step in (item.trace or [])
                ]
                result.steps = sum(int(item.steps or 0) for item in run_results)
                result.cost = sum(float(item.cost or 0.0) for item in run_results)
                result.input_tokens = sum(
                    int(item.input_tokens or 0) for item in run_results
                )
                result.output_tokens = sum(
                    int(item.output_tokens or 0) for item in run_results
                )
                result.error_count = sum(
                    int(item.error_count or 0) for item in run_results
                )
                result.implementer_steps_total = sum(
                    int(
                        item.steps
                        if getattr(item, "implementer_steps_total", None) is None
                        else item.implementer_steps_total
                    )
                    for item in run_results
                )
                result.execution_evidence = dict(
                    getattr(run_results[-1], "execution_evidence", {}) or {}
                )
                result.execution_evidence["gate_continuation_count"] = (
                    len(run_results) - 1
                )
                result.execution_evidence["gate_chunk_renewal_count"] = (
                    continuation_chunks_used
                )
                result.execution_evidence["gate_continuation_directives"] = (
                    continuation_directives
                )

            finish_result = None
            max_steps_exhausted = False
            if result.trace:
                last = result.trace[-1]
                if last.info.get("finished") and last.info.get("finish_result"):
                    finish_result = last.info["finish_result"]
                max_steps_exhausted = bool(last.info.get("max_steps_exhausted", False))
            try:
                max_steps_actual = int(self.env.get_basic_info().max_steps)
            except Exception:
                max_steps_actual = result.steps

            trace_serializable = [_make_serializable(step) for step in result.trace] if result.trace else []

            execution_evidence = _make_serializable(
                getattr(result, "execution_evidence", {}) or {}
            )
            branch_steps_before = int(
                getattr(self.env, "_solver_branch_steps_remaining", 0) or 0
            )
            execution_evidence["branch_steps_remaining"] = max(
                0,
                branch_steps_before
                - int(
                    result.steps
                    if getattr(result, "implementer_steps_total", None) is None
                    else result.implementer_steps_total
                ),
            )
            if continuation_directives:
                execution_evidence["gate_control_reduced"] = True
            return {
                "model": real_model,
                "steps_taken": int(
                    result.steps
                    if getattr(result, "implementer_steps_total", None) is None
                    else result.implementer_steps_total
                ),
                "done": result.done,
                "cost": result.cost,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "error_count": int(result.error_count or 0),
                "finish_result": finish_result,
                "max_steps_exhausted": max_steps_exhausted,
                "execution_evidence": execution_evidence,
                "gate_directive": (
                    continuation_directives[-1]
                    if continuation_directives else None
                ),
                "trace": trace_serializable,
                "statistics": {
                    "total_steps": result.steps,
                    "execution_steps": result.implementer_steps_total,
                    "error_count": int(result.error_count or 0),
                    "max_steps": max_steps_actual,
                    "max_steps_exhausted": max_steps_exhausted,
                },
            }

        except Exception as e:
            logger.error(f"[DelegateTool] Error: {e}")
            return {
                "error": str(e),
                "steps_taken": int(getattr(e, "implementer_steps_total", 0) or 0),
                "done": False,
                "cost": 0.0,
            }

        finally:
            if original_instruction is not None and hasattr(self.env, 'instruction'):
                self.env.instruction = original_instruction
            if aci_manager is not None:
                aci_manager.read_only = original_read_only
            if original_config_max_steps is not None and hasattr(self.env, "config"):
                self.env.config.max_steps = original_config_max_steps
