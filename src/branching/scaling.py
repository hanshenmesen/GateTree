"""Experimental independent solver frontiers with unchanged two-role policies."""
from .manager import BranchManager


class IndependentBranchManager:
    """Route frontier operations by solver identity, not by strategy role.

    The historical manager has no cross-frontier control decisions. Giving each
    solver its own manager preserves its policy/transition behavior while the
    orchestrator still provides one shared Gate and evidence ledger to all.
    """

    def __init__(self, task_id, *, profiles, **kwargs):
        self._managers = {}
        self._owners = {}
        for tid, profile in enumerate(profiles):
            manager = BranchManager(f"{task_id}:solver{tid}", **kwargs)
            # The existing manager's integer API ordinarily chooses by parity.
            # Here the explicitly requested role is authoritative, including N1-E.
            manager.direction_for = lambda unused_tid, role=profile: role
            self._managers[tid] = manager

    def policy_for(self, thread_id):
        return self._managers[thread_id].policy_for(thread_id)

    def expand(self, thread_id, **kwargs):
        manager = self._managers[thread_id]
        node = manager.expand(thread_id, **kwargs)
        self._owners[node.branch_id] = manager
        return node

    def promote(self, branch_id):
        return self._owners[branch_id].promote(branch_id)

    def prune(self, branch_id, **kwargs):
        return self._owners[branch_id].prune(branch_id, **kwargs)

    def observe(self, thread_id, observation):
        return self._managers[thread_id].observe(thread_id, observation)
