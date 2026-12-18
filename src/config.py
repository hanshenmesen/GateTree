"""Configuration for the SWE-bench orchestrator."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import yaml

_REMOVED_CONFIG_FIELDS = {
    "ablation_mode",
    "homogeneous_worker_profile",
    "n_solvers",
    "internal_branch_count",
    "implementer_models",
    "solver_start_stagger_seconds",
    "auto_submit_on_done_handoff",
    "gate_enabled",
    "shared_lessons_enabled",
    "plan_regulator_enabled",
    "gate_require_evidence",
    "gate_active_observation_enabled",
    "branch_proposal_mode",
    "initial_dual_probe_enabled",
    "branch_probe_steps",
    "progressive_widening_enabled",
    "progressive_widening_margin",
    "branch_execution_reserve_steps",
    "finalization_enabled",
    "finalization_max_steps",
}

_KNOWN_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "max", "xhigh"}
)


@dataclass
class SWEBenchOrchestraConfig:
    """SWE-bench Orchestra configuration."""

    # Models
    planner_model: str
    implementer_model: str

    # Dataset
    dataset_name: str = "princeton-nlp/SWE-bench_Verified"
    split: str = "test"
    subset_seed: Optional[int] = None
    subset_sizes: Optional[Dict[str, int]] = None
    subset_role: Optional[str] = None
    selected_ids_file: Optional[Path] = None

    # Task settings
    max_tasks: Optional[int] = None
    max_steps: int = 50                          # Worker response turns available to each branch
    max_attempts: int = 7                        # permits five delegations, one emergency replan, and submit
    probe_max_steps: int = 10                    # hard cap for any read-only delegation
    delegation_max_steps: int = 15               # logical Worker turns per implementation delegation
    protected_implementation_steps: int = 45     # tail budget reserved for patch/fix/verify work
    emergency_patch_steps: int = 15              # one bounded extension when the branch still has no patch
    require_source_patch_for_submit: bool = True # never spend an official grade on an empty/test-only diff
    require_valid_patch_for_submit: bool = True  # reject generated artifacts and diff hygiene failures
    require_current_revision_verification_for_submit: bool = True
                                                 # require a passing test/build/static/reproduction check

    # Execution
    # Maximum simultaneously active solver branches, not framework tasks.
    # In pass@2 mode, two branch slots are reserved for each active task.
    max_concurrency: int = 2
    docker_timeout: int = 300                    # per-shell-command timeout (docker exec)
    planner_step_timeout: int = 600               # per-Planner LLM-call liveness cap
    planner_step_timeout_retries: int = 0         # avoid duplicate work after client timeout
    step_timeout: int = 120                      # per-step LLM-call cap
    step_timeout_retries: int = 1                # retry a timed-out LLM turn before replanning
    grading_timeout: int = 300                   # cap on the eval.sh verification run
    task_max_wall_clock_seconds: int = 480       # per-task overall cap
    grading_reserve_seconds: int = 120           # wall-clock kept back for the final grade: the
                                                 # solver self-stops agent work this many seconds
                                                 # before the cap so a force-submit can grade inside it.
    task_token_budget: int = 1_000_000           # per-branch token cap. 0 disables.

    branch_start_stagger_seconds: float = 0.0    # optional delay between branch launches
    task_lease_dir: Optional[Path] = None         # optional shared work-stealing namespace
    task_lease_ttl_seconds: float = 10_800.0      # renewed while a claimed task is active

    # GateTree control plane. Conservative/exploratory are first-class pass@2
    # branches: separate containers, budgets, patches, submissions, and grades.
    # They share Gate-admitted evidence and a ledger whose execution leases are
    # namespaced per branch, so neither branch can block the other.
    dual_branch_enabled: bool = True
    # Explicit experimental solver roles; None preserves the original N=2.
    branch_profiles: Optional[list[str]] = None

    # Domain-neutral Gate execution control. ``shadow`` computes and audits the
    # same directives as enforcement without changing the selected tool action;
    # this is the safe default for rollout and makes switching to ``enforce`` a
    # configuration-only change.
    gate_control_mode: str = "shadow"           # "off", "shadow", or "enforce"
    gate_selection_mode: str = "llm"            # "llm" semantic routing or deterministic fallback
    gate_model: Optional[str] = None              # null -> planner_model
    gate_selection_min_tokens: int = 2048        # dynamic capsule budget lower bound
    gate_selection_max_tokens: int = 16384       # dynamic capsule budget upper bound
    gate_selection_completion_tokens: int = 512  # bounded structured selector response
    gate_selection_timeout_seconds: float = 45.0
    gate_submit_judge_enabled: bool = False       # LLM confirmation before auto-submit
    gate_submit_judge_completion_tokens: int = 1024
    gate_submit_judge_timeout_seconds: float = 60.0
    gate_worker_continuation_enabled: bool = True
                                                 # let Gate continue a persistent Worker
                                                 # only while evidence/progress is monotonic
    gate_worker_max_continuation_chunks: int = 1
                                                 # bounded 15-step renewals without a Planner call

    # ImplementerAgent memory clamps
    implementer_max_memory: int = 8              # raw records retained before summarization
    implementer_max_obs_chars: int = 2000        # per-observation/action char cap
    implementer_max_thinking_chars: int = 500    # per-`thinking` field char cap
    implementer_max_summary_chars: int = 4000    # hard cap for unified compressed memory
    memory_summary_max_tokens: Optional[int] = 1200
    implementer_max_tokens: Optional[int] = None  # per-call Worker completion cap; null inherits model default
    persistent_worker_enabled: bool = True        # retain one Worker + Memory per branch across replans
    implementer_max_commands_per_turn: int = 16  # anomaly guard; batch still shares one Worker step

    summarizer_model: Optional[str] = "google/gemini-3-flash-preview"
                                                 # LLM for memory compression; null in YAML → fall back to implementer_model
    memory_compaction_mode: str = "deterministic" # "llm" (LLM summarizer) or "deterministic" (zero-cost structured)
    note_verifier_mode: str = "deterministic"    # Gate note hygiene only; this is not a VerifierAgent.
                                                 # "deterministic" is rule-based/free; "llm" adds one call per step.

    # Shared-lessons feature flags.
    tried_admission_filter: bool = True
    patch_summary_enabled: bool = True
    claims_enabled: bool = True

    # PATCH_SUMMARY mechanics. The two enabled defaults only nudge the Worker to
    # hand a verified patch back; they never submit or grade automatically.
    patch_ready_checkpoint_enabled: bool = True
    patch_ready_auto_finish_after_steps: Optional[int] = 1
                                                 # strict evidence still gates submission; null disables
    peer_patch_checkpoint_enabled: bool = False
    implementer_fast_finish_prompt_enabled: bool = True
    peer_patch_protocol_enabled: bool = False
    patch_summary_timing_rule_enabled: bool = False
    patch_summary_finish_handoff_enabled: bool = True
    patch_summary_latest_wins_enabled: bool = True
    patch_summary_lifecycle_enabled: bool = True
    implementer_strategy_prompt_enabled: bool = True

    # Shared-lessons render windows + mode
    shared_lessons_implementer_window_tokens: int = 1000
    shared_lessons_planner_window_tokens: int = 2000
    shared_lessons_render_mode: str = "full"
                                                 # "full"                  = legacy selected notes
                                                 # "peer_digest"           = high-signal peer notes only
                                                 # "patch_digest"          = finalized peer PATCH_SUMMARY only
                                                 # "patch_fail_digest"     = patch_digest + peer FAIL
                                                 # "patch_evidence_digest" = PlannerAgent sees patch_digest; ImplementerAgent also sees peer FACT/OBSERVED
                                                 # "patch_selective_unfold" = PATCH_SUMMARY overview + recent FAIL details

    planner_max_tokens: Optional[int] = 16_384   # cap on PlannerAgent completion; null in YAML disables
    planner_reasoning_effort: Optional[str] = None
                                                 # role-local override; null inherits the model config

    # Stable-prefix layout benefits automatic provider caches (including vLLM);
    # explicit cache_control is still emitted only for known compatible routes.
    prompt_cache_enabled: bool = True
    prompt_cache_min_prefix_chars: int = 8000

    # Output
    result_folder: Path = field(default_factory=lambda: Path("workspace/logs"))
    trajectory_dir: Optional[Path] = None
    csv_summary_path: Optional[Path] = None
    timestamp: Optional[str] = None

    env_init: Optional[Dict[str, str]] = None
    cache_dir: Optional[str] = None              # HuggingFace cache directory
    window_size: int = 100                       # ACI file-view window size

    def __post_init__(self) -> None:
        """Warn on time-budget settings that can't physically fit.

        The per-task wall-clock cap must accommodate the final official grade
        (`grading_timeout`) plus some agent working time; otherwise a submit's
        eval gets guillotined by the cap and a possibly-correct fix is recorded
        as a failure. `grading_reserve_seconds` is the slice the solver keeps
        back for that grade, so it must be < the cap too.
        """
        if self.branch_profiles is not None:
            if not isinstance(self.branch_profiles, (list, tuple)) or not 1 <= len(self.branch_profiles) <= 8:
                raise ValueError("branch_profiles must contain 1 to 8 roles")
            if any(p not in ("conservative", "exploratory") for p in self.branch_profiles):
                raise ValueError("branch_profiles accepts conservative/exploratory only")
            self.branch_profiles = list(self.branch_profiles)
        cap = self.task_max_wall_clock_seconds
        if cap and self.grading_timeout >= cap:
            self._warn(
                f"grading_timeout={self.grading_timeout}s >= "
                f"task_max_wall_clock_seconds={cap}s: a submit's grading can be "
                f"cancelled by the task cap. Lower grading_timeout or raise the cap."
            )
        if cap and self.grading_reserve_seconds >= cap:
            self._warn(
                f"grading_reserve_seconds={self.grading_reserve_seconds}s >= "
                f"task_max_wall_clock_seconds={cap}s: the solver would self-stop "
                f"immediately, leaving no time for agent work."
            )
        if self.note_verifier_mode not in ("deterministic", "llm"):
            self._warn(
                f"note_verifier_mode={self.note_verifier_mode!r} is not "
                "'deterministic' or 'llm'; the runner falls back to deterministic."
            )
        if self.memory_compaction_mode not in ("deterministic", "llm"):
            self._warn(
                f"memory_compaction_mode={self.memory_compaction_mode!r} is not "
                "'deterministic' or 'llm'; falling back to deterministic."
            )
            self.memory_compaction_mode = "deterministic"
        if self.planner_reasoning_effort is not None:
            effort = str(self.planner_reasoning_effort).strip().lower()
            if not effort:
                self.planner_reasoning_effort = None
            elif effort not in _KNOWN_REASONING_EFFORTS:
                allowed = ", ".join(sorted(_KNOWN_REASONING_EFFORTS))
                raise ValueError(
                    "planner_reasoning_effort must be null or one of "
                    f"{allowed}; got {self.planner_reasoning_effort!r}"
                )
            else:
                self.planner_reasoning_effort = effort
        self.gate_control_mode = str(self.gate_control_mode or "shadow").lower()
        if self.gate_control_mode not in {"off", "shadow", "enforce"}:
            self._warn(
                f"gate_control_mode={self.gate_control_mode!r} is invalid; "
                "falling back to 'shadow'."
            )
            self.gate_control_mode = "shadow"
        self.gate_selection_mode = str(
            self.gate_selection_mode or "llm"
        ).lower()
        if self.gate_selection_mode not in {"deterministic", "llm"}:
            self._warn(
                f"gate_selection_mode={self.gate_selection_mode!r} is invalid; "
                "falling back to 'llm'."
            )
            self.gate_selection_mode = "llm"
        self.gate_model = (
            str(self.gate_model).strip() if self.gate_model is not None else None
        ) or None
        self.gate_selection_min_tokens = max(
            1, int(self.gate_selection_min_tokens)
        )
        self.gate_selection_max_tokens = max(
            self.gate_selection_min_tokens,
            int(self.gate_selection_max_tokens),
        )
        self.gate_selection_completion_tokens = max(
            64, int(self.gate_selection_completion_tokens)
        )
        self.gate_selection_timeout_seconds = max(
            0.0, float(self.gate_selection_timeout_seconds)
        )
        self.gate_submit_judge_enabled = bool(self.gate_submit_judge_enabled)
        self.gate_submit_judge_completion_tokens = max(
            128, int(self.gate_submit_judge_completion_tokens)
        )
        self.gate_submit_judge_timeout_seconds = max(
            0.0, float(self.gate_submit_judge_timeout_seconds)
        )
        self.gate_worker_continuation_enabled = bool(
            self.gate_worker_continuation_enabled
        )
        self.gate_worker_max_continuation_chunks = max(
            0, int(self.gate_worker_max_continuation_chunks)
        )
        if self.max_concurrency < 1:
            self._warn(
                f"max_concurrency={self.max_concurrency} is invalid; clamping to 1 branch slot."
            )
            self.max_concurrency = 1
    @staticmethod
    def _warn(msg: str) -> None:
        try:
            from base.engine.logs import logger
            logger.warning(f"[SWEBenchOrchestraConfig] {msg}")
        except Exception:
            pass

    @classmethod
    def load(cls, config_path: Path | str) -> "SWEBenchOrchestraConfig":
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        removed = sorted(_REMOVED_CONFIG_FIELDS.intersection(raw))
        if removed:
            raise ValueError(
                "removed config field(s): "
                + ", ".join(removed)
                + "; use implementer_model, branch_start_stagger_seconds, and "
                "dual_branch_enabled. Gate/shared context/plan regulation are "
                "framework invariants"
            )

        planner_model = raw.get("planner_model")
        if not planner_model:
            raise ValueError("planner_model is required")

        implementer_model = raw.get("implementer_model")
        if not implementer_model:
            raise ValueError("implementer_model is required")

        dataset_name = raw.get("dataset_name", "princeton-nlp/SWE-bench_Verified")
        split = raw.get("split", "test")

        subset_seed = raw.get("subset_seed")
        if subset_seed is not None:
            subset_seed = int(subset_seed)

        subset_sizes = raw.get("subset_sizes")
        if subset_sizes:
            subset_sizes = {
                str(k): int(v)
                for k, v in subset_sizes.items()
                if v is not None
            }

        subset_role = raw.get("subset_role")

        result_folder = cls._resolve_path(
            raw.get("result_folder", "workspace/logs"),
            config_path,
        )

        trajectory_dir = raw.get("trajectory_dir")
        if trajectory_dir:
            trajectory_dir = cls._resolve_path(trajectory_dir, config_path)

        csv_summary_path = raw.get("csv_summary_path")
        if csv_summary_path:
            csv_summary_path = cls._resolve_path(csv_summary_path, config_path)

        selected_ids_file = raw.get("selected_ids_file")
        if selected_ids_file:
            selected_ids_file = cls._resolve_path(selected_ids_file, config_path)
        task_lease_dir = raw.get("task_lease_dir")
        if task_lease_dir:
            task_lease_dir = cls._resolve_path(task_lease_dir, config_path)

        return cls(
            planner_model=str(planner_model),
            implementer_model=str(implementer_model),
            dataset_name=str(dataset_name),
            split=str(split),
            subset_seed=subset_seed,
            subset_sizes=subset_sizes,
            subset_role=subset_role,
            selected_ids_file=selected_ids_file,
            max_tasks=raw.get("max_tasks"),
            max_steps=int(raw.get("max_steps", 50)),
            max_attempts=int(raw.get("max_attempts", 7)),
            probe_max_steps=max(1, int(raw.get("probe_max_steps", 10))),
            delegation_max_steps=max(1, int(raw.get("delegation_max_steps", 15))),
            protected_implementation_steps=max(
                0, int(raw.get("protected_implementation_steps", 45))
            ),
            emergency_patch_steps=max(0, int(raw.get("emergency_patch_steps", 15))),
            require_source_patch_for_submit=bool(
                raw.get("require_source_patch_for_submit", True)
            ),
            require_valid_patch_for_submit=bool(
                raw.get("require_valid_patch_for_submit", True)
            ),
            require_current_revision_verification_for_submit=bool(
                raw.get("require_current_revision_verification_for_submit", True)
            ),
            max_concurrency=int(raw.get("max_concurrency", 2)),
            docker_timeout=int(raw.get("docker_timeout", 300)),
            planner_step_timeout=int(raw.get("planner_step_timeout", 600)),
            planner_step_timeout_retries=max(
                0, int(raw.get("planner_step_timeout_retries", 0))
            ),
            step_timeout=int(raw.get("step_timeout", 120)),
            step_timeout_retries=max(0, int(raw.get("step_timeout_retries", 1))),
            grading_timeout=int(raw.get("grading_timeout", 300)),
            task_max_wall_clock_seconds=int(raw.get("task_max_wall_clock_seconds", 480)),
            grading_reserve_seconds=int(raw.get("grading_reserve_seconds", 120)),
            task_token_budget=int(raw.get("task_token_budget", 1_000_000)),
            branch_start_stagger_seconds=float(
                raw.get("branch_start_stagger_seconds", 0.0)
            ),
            task_lease_dir=task_lease_dir,
            task_lease_ttl_seconds=max(
                1.0, float(raw.get("task_lease_ttl_seconds", 10_800.0))
            ),
            dual_branch_enabled=bool(raw.get("dual_branch_enabled", True)),
            branch_profiles=raw.get("branch_profiles"),
            gate_control_mode=str(raw.get("gate_control_mode", "shadow")).lower(),
            gate_selection_mode=str(raw.get("gate_selection_mode", "llm")).lower(),
            gate_model=(
                str(raw["gate_model"])
                if raw.get("gate_model") is not None
                else None
            ),
            gate_selection_min_tokens=int(
                raw.get("gate_selection_min_tokens", 2048)
            ),
            gate_selection_max_tokens=int(
                raw.get("gate_selection_max_tokens", 16384)
            ),
            gate_selection_completion_tokens=int(
                raw.get("gate_selection_completion_tokens", 512)
            ),
            gate_selection_timeout_seconds=float(
                raw.get("gate_selection_timeout_seconds", 45.0)
            ),
            gate_submit_judge_enabled=bool(
                raw.get("gate_submit_judge_enabled", False)
            ),
            gate_submit_judge_completion_tokens=int(
                raw.get("gate_submit_judge_completion_tokens", 1024)
            ),
            gate_submit_judge_timeout_seconds=float(
                raw.get("gate_submit_judge_timeout_seconds", 60.0)
            ),
            gate_worker_continuation_enabled=bool(
                raw.get("gate_worker_continuation_enabled", True)
            ),
            gate_worker_max_continuation_chunks=max(
                0, int(raw.get("gate_worker_max_continuation_chunks", 1))
            ),
            implementer_max_memory=int(raw.get("implementer_max_memory", 8)),
            implementer_max_obs_chars=int(raw.get("implementer_max_obs_chars", 2000)),
            implementer_max_thinking_chars=int(raw.get("implementer_max_thinking_chars", 500)),
            implementer_max_summary_chars=int(raw.get("implementer_max_summary_chars", 4000)),
            memory_summary_max_tokens=(
                max(1, int(raw["memory_summary_max_tokens"]))
                if "memory_summary_max_tokens" in raw and raw["memory_summary_max_tokens"] is not None
                else (None if "memory_summary_max_tokens" in raw else 1200)
            ),
            implementer_max_tokens=(
                max(1, int(raw["implementer_max_tokens"]))
                if raw.get("implementer_max_tokens") is not None
                else None
            ),
            persistent_worker_enabled=bool(raw.get("persistent_worker_enabled", True)),
            implementer_max_commands_per_turn=max(
                1, int(raw.get("implementer_max_commands_per_turn", 16))
            ),
            # `summarizer_model: null` in YAML → memory falls back to implementer_model.
            # Omitting the key entirely → gemini-flash default.
            summarizer_model=raw.get("summarizer_model", "google/gemini-3-flash-preview"),
            memory_compaction_mode=str(raw.get("memory_compaction_mode", "deterministic")).lower(),
            note_verifier_mode=str(raw.get("note_verifier_mode", "deterministic")).lower(),
            tried_admission_filter=bool(raw.get("tried_admission_filter", True)),
            patch_summary_enabled=bool(raw.get("patch_summary_enabled", True)),
            claims_enabled=bool(raw.get("claims_enabled", True)),
            patch_ready_checkpoint_enabled=bool(raw.get("patch_ready_checkpoint_enabled", True)),
            patch_ready_auto_finish_after_steps=(
                None
                if raw.get("patch_ready_auto_finish_after_steps", 1) is None
                else max(0, int(raw.get("patch_ready_auto_finish_after_steps", 1)))
            ),
            peer_patch_checkpoint_enabled=bool(raw.get("peer_patch_checkpoint_enabled", False)),
            implementer_fast_finish_prompt_enabled=bool(raw.get("implementer_fast_finish_prompt_enabled", True)),
            peer_patch_protocol_enabled=bool(raw.get("peer_patch_protocol_enabled", False)),
            patch_summary_timing_rule_enabled=bool(raw.get("patch_summary_timing_rule_enabled", False)),
            patch_summary_finish_handoff_enabled=bool(raw.get("patch_summary_finish_handoff_enabled", True)),
            patch_summary_latest_wins_enabled=bool(raw.get("patch_summary_latest_wins_enabled", True)),
            patch_summary_lifecycle_enabled=bool(raw.get("patch_summary_lifecycle_enabled", True)),
            implementer_strategy_prompt_enabled=bool(raw.get("implementer_strategy_prompt_enabled", True)),
            shared_lessons_implementer_window_tokens=int(raw.get("shared_lessons_implementer_window_tokens", 1000)),
            shared_lessons_planner_window_tokens=int(raw.get("shared_lessons_planner_window_tokens", 2000)),
            shared_lessons_render_mode=str(raw.get("shared_lessons_render_mode", "full")).lower(),
            planner_max_tokens=(
                int(raw["planner_max_tokens"])
                if "planner_max_tokens" in raw and raw["planner_max_tokens"] is not None
                else (None if "planner_max_tokens" in raw else 16_384)
            ),
            planner_reasoning_effort=(
                str(raw["planner_reasoning_effort"]).strip().lower()
                if raw.get("planner_reasoning_effort") is not None
                else None
            ),
            prompt_cache_enabled=bool(raw.get("prompt_cache_enabled", True)),
            prompt_cache_min_prefix_chars=int(raw.get("prompt_cache_min_prefix_chars", 8000)),
            result_folder=result_folder,
            trajectory_dir=trajectory_dir,
            csv_summary_path=csv_summary_path,
            env_init=raw.get("env_init"),
            cache_dir=raw.get("cache_dir"),
            window_size=int(raw.get("window_size", 100)),
        )

    @staticmethod
    def _resolve_path(path_str: str, config_path: Path) -> Path:
        """Resolve path relative to config file or project root."""
        path = Path(path_str)
        if path.is_absolute():
            return path
        rel_to_config = config_path.parent / path
        if rel_to_config.exists():
            return rel_to_config.resolve()
        PROJECT_ROOT = Path(__file__).parent.parent
        return (PROJECT_ROOT / path).resolve()
