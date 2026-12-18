# Adapted from FoundationAgents/AOrchestra:
# https://github.com/FoundationAgents/AOrchestra
#
# Copyright notice and license of the original project are retained
# in accordance with the Apache License, Version 2.0.
# This file includes modifications for the current project.

"""Submission action with benchmark-agnostic repository quality gates."""
from __future__ import annotations

from typing import Any, Dict

from pydantic import Field

from base.agent.base_action import BaseAction
from base.engine.logs import logger
from src.repo_state import inspect_repo_patch, submission_block_reason


class SubmitTool(BaseAction):
    """Submit the current environment after deterministic readiness checks."""

    name: str = "submit"
    description: str = "Verify readiness, then run the environment's final evaluation"
    parameters: Dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Why the current deliverable is ready",
                },
            },
            "required": ["reason"],
        }
    )

    env: Any = Field(default=None, exclude=True)
    require_source_patch: bool = Field(default=True)
    require_valid_patch: bool = Field(default=True)
    require_current_revision_verification: bool = Field(default=False)
    evidence_provider: Any = Field(default=None, exclude=True)
    branch_id: str = Field(default="")
    semantic_gate_approval: Dict[str, Any] = Field(default_factory=dict, exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def __init__(
        self,
        env,
        require_source_patch: bool = True,
        require_valid_patch: bool = True,
        require_current_revision_verification: bool = False,
        evidence_provider: Any = None,
        branch_id: str = "",
    ):
        super().__init__()
        self.env = env
        self.require_source_patch = bool(require_source_patch)
        self.require_valid_patch = bool(require_valid_patch)
        self.require_current_revision_verification = bool(
            require_current_revision_verification
        )
        self.evidence_provider = evidence_provider
        self.branch_id = str(branch_id or "")
        self.semantic_gate_approval = {}

    def authorize_semantic_gate_once(self, judgment: Any) -> None:
        """Allow one normal submit after an explicit semantic Gate approval.

        The approval bypasses only advisory local evidence gates. Repository
        patch presence and hygiene remain mandatory in ``_submit``.
        """
        if hasattr(judgment, "to_dict"):
            judgment = judgment.to_dict()
        self.semantic_gate_approval = dict(judgment or {})

    def _evidence_ids(self, method_name: str, **kwargs: Any) -> tuple[str, ...]:
        provider = self.evidence_provider
        method = getattr(provider, method_name, None) if provider is not None else None
        if method is None:
            return ()
        if self.branch_id:
            kwargs.setdefault("branch_id", self.branch_id)
        try:
            return tuple(method(**kwargs) or ())
        except TypeError:
            # A provider that cannot evaluate artifact-scoped freshness cannot
            # authorize submission. Less-sensitive failure lookups retain a
            # narrow compatibility fallback.
            if kwargs.get("require_scoped") or kwargs.get(
                "artifact_fingerprint"
            ):
                return ()
            for key in (
                "artifact_fingerprint",
                "require_scoped",
                "repo_revision",
                "branch_id",
            ):
                kwargs.pop(key, None)
                try:
                    return tuple(method(**kwargs) or ())
                except TypeError:
                    continue
            return ()

    async def __call__(self, reason: str = "") -> Dict:
        """Execute a normal, readiness-gated submission."""
        approval = dict(self.semantic_gate_approval or {})
        self.semantic_gate_approval = {}
        return await self._submit(
            reason=reason,
            bypass_evidence_gates=False,
            semantic_gate_approval=approval,
        )

    async def force_grade(self, reason: str = "") -> Dict:
        """Grade a valid partial deliverable at a terminal resource boundary.

        Source-patch and hygiene checks remain mandatory. Only the advisory local
        evidence gates are bypassed because there is no remaining agent budget to
        act on them; withholding the official grade would otherwise discard a
        measurable non-empty deliverable.
        """
        return await self._submit(
            reason=reason,
            bypass_evidence_gates=True,
            semantic_gate_approval={},
        )

    async def _submit(
        self,
        *,
        reason: str,
        bypass_evidence_gates: bool,
        semantic_gate_approval: Dict[str, Any],
    ) -> Dict:
        """Run deterministic patch checks and, when allowed, final evaluation."""
        logger.info(f"[SubmitTool] Called with reason: {reason}")
        logger.info(
            "[SubmitTool] Container status: _container_started="
            f"{getattr(self.env, '_container_started', 'N/A')}"
        )

        patch = None
        if (
            self.require_source_patch
            or self.require_valid_patch
            or self.require_current_revision_verification
        ):
            patch = await inspect_repo_patch(self.env)
            error, detail = submission_block_reason(
                patch,
                require_nonempty=self.require_source_patch,
                require_valid=self.require_valid_patch,
            )
            if error:
                logger.warning(f"[SubmitTool] Blocking submission: {error}: {detail}")
                return {
                    "success": False,
                    "reward": 0.0,
                    "done": False,
                    "blocked": True,
                    "error": error,
                    "detail": detail,
                    "execution_evidence": patch,
                }

        semantic_gate_approved = bool(
            semantic_gate_approval
            and str(semantic_gate_approval.get("decision", "")).upper() == "SUBMIT"
        )
        if bypass_evidence_gates:
            logger.warning(
                "[SubmitTool] Terminal force-grade bypasses local evidence gates; "
                "patch readiness checks remain enforced"
            )
        elif semantic_gate_approved:
            logger.info(
                "[SubmitTool] Semantic LLM Gate approved submission; bypassing "
                "advisory local evidence gates while retaining patch readiness checks"
            )
        else:
            failure_method = (
                "unresolved_validation_failure_ids"
                if hasattr(self.evidence_provider, "unresolved_validation_failure_ids")
                else "unresolved_regression_failure_ids"
            )
            artifact_fingerprint = str(
                (patch or {}).get("artifact_fingerprint")
                or (patch or {}).get("repo_revision")
                or ""
            )
            blocking_failures = self._evidence_ids(
                failure_method,
                repo_revision=artifact_fingerprint or None,
            )
            if blocking_failures:
                return {
                    "success": False,
                    "reward": 0.0,
                    "done": False,
                    "blocked": True,
                    "error": "unresolved_validation_failure",
                    "blocking_evidence_ids": list(blocking_failures),
                }
            if self.require_current_revision_verification:
                verification_ids = self._evidence_ids(
                    "verification_ids",
                    local_only=True,
                    repo_revision=artifact_fingerprint or None,
                    artifact_fingerprint=artifact_fingerprint or None,
                    require_scoped=True,
                )
                if not verification_ids:
                    return {
                        "success": False,
                        "reward": 0.0,
                        "done": False,
                        "blocked": True,
                        "error": "current_revision_verification_required",
                        "artifact_fingerprint": artifact_fingerprint or None,
                    }
        if not hasattr(self.env, "_container_started") or not self.env._container_started:
            logger.error("[SubmitTool] No container running! Cannot run tests.")
            return {
                "success": False,
                "reward": 0.0,
                "done": True,
                "error": "No container running",
            }

        setattr(
            self.env,
            "_solver_branch_submit_count",
            int(getattr(self.env, "_solver_branch_submit_count", 0) or 0) + 1,
        )

        logger.info("[SubmitTool] Running verification tests...")
        submit_action = {"action": "submit", "params": {}}
        obs, reward, done, info = await self.env.step(submit_action)

        logger.info(f"[SubmitTool] Tests completed: reward={reward}, done={done}")
        return {
            "success": reward == 1,
            "reward": float(reward),
            "done": done,
            "observation": obs,
            "info": info,
            "forced_evidence_bypass": bypass_evidence_gates,
            "semantic_gate_approved": semantic_gate_approved,
            "gate_submit_judgment": semantic_gate_approval or None,
        }
