"""In-memory manager for a conservative/exploratory planning tree."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

from .models import (
    CONSERVATIVE,
    DIRECTIONS,
    EXPLORATORY,
    BranchNode,
    BranchPolicy,
)

AuditSink = Callable[[Mapping[str, Any]], None]


_POLICIES = {
    CONSERVATIVE: {
        "prompt": (
            "Conservative complete solver: reproduce first, make the smallest sound "
            "source fix, run focused checks, and submit its own patch."
        ),
    },
    EXPLORATORY: {
        "prompt": (
            "Exploratory complete solver: pursue an alternative code-path-first "
            "hypothesis, use brief inspection for information gain, then implement, "
            "test, and submit its own patch. Use a bounded read-only probe only when needed."
        ),
    },
}


class BranchManager:
    """Maintain exactly one active frontier in each planning direction.

    Thread ids are mapped deterministically: even ids use the conservative
    frontier and odd ids use the exploratory frontier. Expansion creates a
    candidate child; promotion replaces the active frontier for that direction.
    """

    def __init__(
        self,
        task_id: str,
        *,
        root_context: Optional[Mapping[str, Any]] = None,
        audit_path: Optional[Union[str, Path]] = None,
        event_sink: Optional[AuditSink] = None,
    ) -> None:
        task_id = str(task_id).strip()
        if not task_id:
            raise ValueError("task_id must not be empty")
        self.task_id = task_id
        self.root_id = "%s:root" % task_id
        self._nodes: Dict[str, BranchNode] = {}
        self._active: Dict[str, str] = {}
        self._counters = {direction: 0 for direction in DIRECTIONS}
        self._event_seq = 0
        self._audit_path = Path(audit_path) if audit_path is not None else None
        self._event_sink = event_sink

        root = BranchNode(
            branch_id=self.root_id,
            direction="root",
            parent_id=None,
            context=copy.deepcopy(dict(root_context or {})),
            status="expanded",
            depth=0,
        )
        self._nodes[root.branch_id] = root
        self._emit("root_created", root)
        for direction in DIRECTIONS:
            child = self._new_node(
                direction=direction,
                parent=root,
                context=root.context,
                status="active",
            )
            self._active[direction] = child.branch_id
            self._emit("frontier_created", child)

    def policy_for(self, thread_id: int) -> BranchPolicy:
        """Return the current policy/frontier assigned to ``thread_id``."""
        direction = self.direction_for(thread_id)
        spec = _POLICIES[direction]
        return BranchPolicy(
            branch_id=self._active[direction],
            direction=direction,
            prompt=spec["prompt"],
        )

    @staticmethod
    def direction_for(thread_id: int) -> str:
        try:
            normalized = int(thread_id)
        except (TypeError, ValueError):
            raise ValueError("thread_id must be an integer")
        return CONSERVATIVE if normalized % 2 == 0 else EXPLORATORY

    def active_frontier(self, direction: str) -> BranchNode:
        direction = self._validate_direction(direction)
        return self.get_node(self._active[direction])

    def get_node(self, branch_id: str) -> BranchNode:
        """Return a detached snapshot so callers cannot mutate sibling state."""
        node = self._require_node(branch_id)
        return copy.deepcopy(node)

    def all_nodes(self) -> List[BranchNode]:
        return [copy.deepcopy(self._nodes[key]) for key in sorted(self._nodes)]

    def record(
        self,
        direction: str,
        *,
        parent_id: Optional[str] = None,
        context: Optional[Mapping[str, Any]] = None,
        plan: Any = None,
    ) -> BranchNode:
        """Record a candidate node without changing either active frontier."""
        direction = self._validate_direction(direction)
        parent = self._require_node(parent_id or self._active[direction])
        if parent.direction not in ("root", direction):
            raise ValueError("parent belongs to the other branch direction")
        inherited_context = copy.deepcopy(parent.context)
        if context:
            inherited_context.update(copy.deepcopy(dict(context)))
        child = self._new_node(
            direction=direction,
            parent=parent,
            context=inherited_context,
            plan=copy.deepcopy(parent.plan if plan is None else plan),
            status="candidate",
        )
        self._emit("node_recorded", child)
        return copy.deepcopy(child)

    def expand(
        self,
        branch: Union[str, int],
        *,
        context: Optional[Mapping[str, Any]] = None,
        plan: Any = None,
    ) -> BranchNode:
        """Expand a branch (or a thread's active branch) into one child."""
        parent = self._resolve_node(branch)
        if parent.direction not in DIRECTIONS:
            raise ValueError("expand requires a directional branch")
        return self.record(
            parent.direction,
            parent_id=parent.branch_id,
            context=context,
            plan=plan,
        )

    def observe(
        self,
        branch: Union[str, int],
        observation: Any,
    ) -> BranchNode:
        """Append isolated evidence to one branch frontier."""
        node = self._resolve_node(branch)
        if node.direction not in DIRECTIONS:
            raise ValueError("observations require a directional branch")
        context = copy.deepcopy(node.context)
        observations = list(context.get("observations", []))
        observations.append(copy.deepcopy(observation))
        context["observations"] = observations
        updated = replace(
            node,
            context=context,
        )
        self._nodes[node.branch_id] = updated
        self._emit("observation_recorded", updated)
        return copy.deepcopy(updated)

    def prune(self, branch_id: str, *, reason: str = "") -> BranchNode:
        """Prune a candidate. Active frontiers must be replaced first."""
        node = self._require_node(branch_id)
        if node.direction not in DIRECTIONS:
            raise ValueError("the root node cannot be pruned")
        if self._active[node.direction] == node.branch_id:
            raise ValueError("cannot prune an active frontier; promote a replacement first")
        if node.status == "pruned":
            return copy.deepcopy(node)
        updated = replace(node, status="pruned")
        self._nodes[node.branch_id] = updated
        self._emit("node_pruned", updated, reason=reason)
        return copy.deepcopy(updated)

    def promote(self, branch_id: str) -> BranchNode:
        """Promote the explicitly selected candidate for its own direction."""
        candidate = self._require_node(branch_id)
        direction = self._validate_direction(candidate.direction)
        if candidate.direction != direction or candidate.status not in ("active", "candidate"):
            raise ValueError("only a live node from the selected direction can be promoted")
        current = self._nodes[self._active[direction]]
        if current.branch_id == candidate.branch_id:
            return copy.deepcopy(current)
        self._nodes[current.branch_id] = replace(current, status="superseded")
        promoted = replace(candidate, status="active")
        self._nodes[promoted.branch_id] = promoted
        self._active[direction] = promoted.branch_id
        self._emit("node_promoted", promoted, replaced=current.branch_id)
        return copy.deepcopy(promoted)

    def _resolve_node(self, branch: Union[str, int]) -> BranchNode:
        if isinstance(branch, str) and branch in self._nodes:
            return self._nodes[branch]
        return self._nodes[self.policy_for(int(branch)).branch_id]

    def _new_node(
        self,
        *,
        direction: str,
        parent: BranchNode,
        context: Mapping[str, Any],
        plan: Any = None,
        status: str,
    ) -> BranchNode:
        counter = self._counters[direction]
        self._counters[direction] += 1
        branch_id = "%s:%s:%04d" % (self.task_id, direction, counter)
        node = BranchNode(
            branch_id=branch_id,
            direction=direction,
            parent_id=parent.branch_id,
            context=copy.deepcopy(dict(context)),
            plan=copy.deepcopy(plan),
            status=status,
            depth=parent.depth + 1,
        )
        self._nodes[branch_id] = node
        return node

    def _require_node(self, branch_id: str) -> BranchNode:
        try:
            return self._nodes[branch_id]
        except KeyError:
            raise KeyError("unknown branch_id: %s" % branch_id)

    @staticmethod
    def _validate_direction(direction: Optional[str]) -> str:
        if direction not in DIRECTIONS:
            raise ValueError("direction must be one of %r" % (DIRECTIONS,))
        return str(direction)

    def _emit(self, event: str, node: BranchNode, **details: Any) -> None:
        if self._audit_path is None and self._event_sink is None:
            return
        self._event_seq += 1
        payload = {
            "seq": self._event_seq,
            "event": event,
            "task_id": self.task_id,
            "branch_id": node.branch_id,
            "direction": node.direction,
            "parent_id": node.parent_id,
            "status": node.status,
        }
        payload.update(details)
        if self._event_sink is not None:
            self._event_sink(copy.deepcopy(payload))
        if self._audit_path is not None:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self._audit_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
