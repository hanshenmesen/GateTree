"""Value objects for independent conservative/exploratory branches."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


CONSERVATIVE = "conservative"
EXPLORATORY = "exploratory"
DIRECTIONS = (CONSERVATIVE, EXPLORATORY)


@dataclass(frozen=True)
class BranchPolicy:
    """Stable instructions for one independent planning direction."""

    branch_id: str
    direction: str
    prompt: str


@dataclass(frozen=True)
class BranchNode:
    """Immutable lifecycle snapshot for one branch revision."""

    branch_id: str
    direction: str
    parent_id: Optional[str]
    context: Dict[str, Any] = field(default_factory=dict)
    plan: Any = None
    status: str = "candidate"
    depth: int = 0
