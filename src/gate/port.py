"""Branch-scoped access port for the task-level GateAgent."""
from __future__ import annotations

from typing import Any, Optional, Sequence


class BranchGatePort:
    """Expose one GateAgent as the communication hub of a branch runtime.

    The underlying Gate remains the single writer. This port only supplies
    branch/role/recipient defaults so producers cannot accidentally publish to
    the wrong branch and consumers receive concise delta capsules.
    """

    def __init__(self, gate: Any, branch_id: str):
        self.gate = gate
        self.branch_id = str(branch_id)

    @property
    def feature_flags(self):
        return self.gate.feature_flags

    @property
    def task_ledger(self):
        return self.gate.task_ledger

    @property
    def control_mode(self) -> str:
        return self.gate.control_mode

    @property
    def records(self):
        return self.gate.records

    async def propose(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.propose(*args, **kwargs)

    async def note(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.note(*args, **kwargs)

    async def publish(
        self,
        *,
        producer_role: str,
        message_kind: str,
        content: str,
        type: str = "TRIED",
        audience: Sequence[str] = (),
        visibility: str = "branch",
        priority: int = 0,
        evidence: Any = None,
        thread_id: int = 0,
        delegation_id: Optional[int] = None,
        task_instruction: Optional[str] = None,
        repo_revision: Optional[str] = None,
        portable_across_revisions: bool = False,
        key: Optional[str] = None,
        version: Optional[int] = None,
    ):
        return await self.gate.propose(
            thread_id=thread_id,
            type=type,
            content=content,
            evidence=evidence,
            branch_id=self.branch_id,
            repo_revision=repo_revision,
            delegation_id=delegation_id,
            task_instruction=task_instruction,
            producer_role=producer_role,
            message_kind=message_kind,
            audience=audience,
            visibility=visibility,
            priority=priority,
            portable_across_revisions=portable_across_revisions,
            key=key,
            version=version,
        )

    async def observe_execution(self, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.observe_execution(**kwargs)

    async def preflight_action(self, **kwargs: Any):
        kwargs["branch_id"] = self.branch_id
        return await self.gate.preflight_action(**kwargs)

    async def observe_control_result(self, **kwargs: Any):
        kwargs["branch_id"] = self.branch_id
        return await self.gate.observe_control_result(**kwargs)

    async def judge_submission(self, **kwargs: Any):
        kwargs["branch_id"] = self.branch_id
        return await self.gate.judge_submission(**kwargs)

    async def release_portfolio_budget(self, steps: int) -> int:
        return await self.gate.release_portfolio_budget(
            branch_id=self.branch_id,
            steps=steps,
        )

    async def claim_portfolio_budget(self, steps: int) -> int:
        return await self.gate.claim_portfolio_budget(
            branch_id=self.branch_id,
            steps=steps,
        )

    def render_control_directive(self, branch_id: Optional[str] = None) -> str:
        del branch_id
        return self.gate.render_control_directive(self.branch_id)

    async def render_for(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.render_for(*args, **kwargs)

    async def render(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.render(*args, **kwargs)

    async def render_peer_digest(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.render_peer_digest(*args, **kwargs)

    async def render_patch_selective_unfold(self, *args: Any, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return await self.gate.render_patch_selective_unfold(*args, **kwargs)

    def evidence_ids(self, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return self.gate.evidence_ids(**kwargs)

    def evidence_metadata(self, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return self.gate.evidence_metadata(**kwargs)

    def verification_ids(self, **kwargs: Any):
        kwargs.setdefault("branch_id", self.branch_id)
        return self.gate.verification_ids(**kwargs)

    def latest_repo_revision(self, branch_id: Optional[str] = None):
        return self.gate.latest_repo_revision(branch_id or self.branch_id)

    def __getattr__(self, name: str):
        if name in {"set_control_mode", "_control", "decision_state"}:
            raise AttributeError(
                f"{name} is task-level Gate authority and is not exposed by BranchGatePort"
            )
        return getattr(self.gate, name)
