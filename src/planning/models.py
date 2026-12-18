"""Small immutable data model used by the plan regulator."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Optional, Tuple


class PlanBranch(str, Enum):
    """Supported plan-search lanes."""

    STANDARD = "standard"
    CONSERVATIVE = "conservative"
    EXPLORATORY = "exploratory"


class ErrorCategory(str, Enum):
    """Review/observation outcome categories.

    Execution errors mean that an action did not run successfully. Model errors
    mean that the context/evidence state no longer matches the plan's model.
    Plan errors mean that successful execution still does not establish the
    objective or the evidence the plan promised to produce.
    """

    APPROVED = "approved"
    EXECUTION_ERROR = "execution_error"
    MODEL_ERROR = "model_error"
    PLAN_ERROR = "plan_error"


def _text_tuple(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items: Iterable[Any] = (value,)
    elif isinstance(value, Mapping):
        items = value.keys()
    else:
        try:
            items = iter(value)
        except TypeError:
            items = (value,)
    return tuple(dict.fromkeys(str(item).strip() for item in items if str(item).strip()))


def _evidence_id(value: Any) -> str:
    """Normalize presentation wrappers copied from Gate-rendered evidence."""

    text = str(value or "").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    lowered = text.lower()
    for prefix in ("evidence_id=", "evidence=", "ev="):
        if lowered.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def _evidence_tuple(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        items: Iterable[Any] = (value,)
    elif isinstance(value, Mapping):
        items = value.keys()
    else:
        try:
            items = iter(value)
        except TypeError:
            items = (value,)
    normalized = (_evidence_id(item) for item in items)
    return tuple(dict.fromkeys(item for item in normalized if item))


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (TypeError, ValueError):
        return json.dumps(str(value), ensure_ascii=True)


def _normalize_branch(value: Any) -> PlanBranch:
    if isinstance(value, PlanBranch):
        return value
    normalized = str(value or "").strip().lower()
    prefix = normalized.split(":", 1)[0].split("/", 1)[0]
    aliases = {
        "main": PlanBranch.STANDARD,
        "normal": PlanBranch.STANDARD,
        "standard": PlanBranch.STANDARD,
        "safe": PlanBranch.CONSERVATIVE,
        "conservative": PlanBranch.CONSERVATIVE,
        "explore": PlanBranch.EXPLORATORY,
        "exploratory": PlanBranch.EXPLORATORY,
    }
    if prefix not in aliases:
        raise ValueError(f"unsupported plan branch: {value!r}")
    return aliases[prefix]


def _bool_value(value: Any, default: bool = False) -> bool:
    """Parse planner booleans without treating ``"false"`` as truthy."""

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "y", "1", "on", "enabled"}:
        return True
    if normalized in {"false", "no", "n", "0", "off", "disabled", ""}:
        return False
    return default


@dataclass(frozen=True)
class PlanAssumption:
    """A plan premise and the evidence claimed to support it."""

    claim: str
    evidence_ids: Tuple[str, ...] = ()
    critical: bool = True
    probe: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "claim", str(self.claim).strip())
        object.__setattr__(self, "evidence_ids", _evidence_tuple(self.evidence_ids))
        object.__setattr__(self, "critical", _bool_value(self.critical, True))
        object.__setattr__(self, "probe", _bool_value(self.probe, False))

    @classmethod
    def from_value(cls, value: Any) -> "PlanAssumption":
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            claim = value.get("claim", value.get("assumption", value.get("text", "")))
            return cls(
                claim=str(claim),
                evidence_ids=_evidence_tuple(value.get("evidence_ids", value.get("evidence", ()))),
                critical=_bool_value(value.get("critical"), True),
                probe=_bool_value(value.get("probe"), False),
            )
        return cls(claim=str(value))


def _assumption_tuple(value: Any) -> Tuple[PlanAssumption, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, PlanAssumption, Mapping)):
        values: Iterable[Any] = (value,)
    else:
        try:
            values = iter(value)
        except TypeError:
            values = (value,)
    assumptions = (PlanAssumption.from_value(item) for item in values)
    return tuple(item for item in assumptions if item.claim)


def _decision_steps(decision: Mapping[str, Any]) -> Tuple[str, ...]:
    raw = decision.get("steps", decision.get("actions"))
    if raw is not None:
        if isinstance(raw, str):
            return (raw.strip(),) if raw.strip() else ()
        return tuple(_canonical_json(item) for item in raw)

    action = decision.get("action")
    if action is None:
        return ()
    return (_canonical_json({"action": action, "params": decision.get("params", {})}),)


@dataclass(frozen=True)
class PlanProposal:
    """A planner decision enriched with explicit validity obligations.

    Both semantic hashes deliberately exclude ``context_version`` and evidence
    IDs. ``signature`` includes the branch for proposal audit; the
    ``global_invalid_key`` excludes it so changing direction cannot resurrect
    an invalid feasibility judgment.
    """

    objective: str
    assumptions: Tuple[PlanAssumption, ...]
    evidence_ids: Tuple[str, ...]
    expected_evidence: Tuple[str, ...]
    success_criteria: Tuple[str, ...]
    context_version: str
    branch: PlanBranch
    steps: Tuple[str, ...] = ()
    read_only: bool = False
    probe_scope: Tuple[str, ...] = ()
    signature: str = field(init=False)
    global_invalid_key: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "objective", str(self.objective).strip())
        object.__setattr__(self, "assumptions", _assumption_tuple(self.assumptions))
        direct_evidence = _evidence_tuple(self.evidence_ids)
        assumption_evidence = tuple(
            evidence_id
            for assumption in self.assumptions
            for evidence_id in assumption.evidence_ids
        )
        object.__setattr__(
            self,
            "evidence_ids",
            tuple(dict.fromkeys((*direct_evidence, *assumption_evidence))),
        )
        object.__setattr__(self, "expected_evidence", _text_tuple(self.expected_evidence))
        object.__setattr__(self, "success_criteria", _text_tuple(self.success_criteria))
        object.__setattr__(self, "context_version", str(self.context_version).strip())
        object.__setattr__(self, "branch", _normalize_branch(self.branch))
        object.__setattr__(self, "steps", _text_tuple(self.steps))
        object.__setattr__(self, "read_only", _bool_value(self.read_only, False))
        object.__setattr__(self, "probe_scope", _text_tuple(self.probe_scope))
        object.__setattr__(self, "signature", self._make_signature(include_branch=True))
        object.__setattr__(
            self,
            "global_invalid_key",
            self._make_signature(include_branch=False),
        )

    def _make_signature(self, *, include_branch: bool) -> str:
        semantic_plan = {
            "objective": self.objective,
            "assumptions": sorted(
                (assumption.claim, assumption.critical, assumption.probe)
                for assumption in self.assumptions
            ),
            "expected_evidence": sorted(self.expected_evidence),
            "success_criteria": sorted(self.success_criteria),
            "steps": list(self.steps),
            "read_only": self.read_only,
            "probe_scope": sorted(self.probe_scope),
        }
        if include_branch:
            semantic_plan["branch"] = self.branch.value
        digest = hashlib.sha256(_canonical_json(semantic_plan).encode("utf-8")).hexdigest()
        return digest

    @property
    def is_probe(self) -> bool:
        return any(assumption.probe for assumption in self.assumptions)

    @property
    def is_bounded_read_only_probe(self) -> bool:
        return self.is_probe and self.read_only and bool(self.probe_scope)

    @classmethod
    def from_decision(
        cls,
        decision: Mapping[str, Any],
        branch_id: Any,
        context_version: Any,
    ) -> "PlanProposal":
        """Build a proposal from a planner decision without mutating it."""

        assumptions = _assumption_tuple(decision.get("assumptions", ()))
        evidence_ids = _text_tuple(decision.get("evidence_ids", ()))
        params = decision.get("params", {})
        if not isinstance(params, Mapping):
            params = {}
        return cls(
            objective=str(decision.get("objective", "")),
            assumptions=assumptions,
            evidence_ids=evidence_ids,
            expected_evidence=_text_tuple(decision.get("expected_evidence", ())),
            success_criteria=_text_tuple(decision.get("success_criteria", ())),
            context_version=str(context_version),
            branch=_normalize_branch(branch_id),
            steps=_decision_steps(decision),
            read_only=_bool_value(
                decision.get("read_only", params.get("read_only")),
                False,
            ),
            probe_scope=_text_tuple(
                decision.get(
                    "probe_scope",
                    decision.get(
                        "allowed_probe_scope",
                        params.get("probe_scope", params.get("allowed_probe_scope", ())),
                    ),
                )
            ),
        )


@dataclass(frozen=True)
class PlanNode(PlanProposal):
    """A proposal placed in a plan tree.

    The optional parent link does not affect the semantic plan signature.
    """

    parent_signature: Optional[str] = None

    @classmethod
    def from_proposal(
        cls,
        proposal: PlanProposal,
        parent_signature: Optional[str] = None,
    ) -> "PlanNode":
        return cls(
            objective=proposal.objective,
            assumptions=proposal.assumptions,
            evidence_ids=proposal.evidence_ids,
            expected_evidence=proposal.expected_evidence,
            success_criteria=proposal.success_criteria,
            context_version=proposal.context_version,
            branch=proposal.branch,
            steps=proposal.steps,
            read_only=proposal.read_only,
            probe_scope=proposal.probe_scope,
            parent_signature=parent_signature,
        )


@dataclass(frozen=True)
class RepairContract:
    """Evidence constraints that can reopen an invalid feasibility model."""

    invalid_key: str
    missing_evidence: Tuple[str, ...] = ()
    allowed_probe_scope: Tuple[str, ...] = ()
    evidence_types: Tuple[str, ...] = ("FACT", "OBSERVED", "FAIL", "PATCH_SUMMARY")

    def __post_init__(self) -> None:
        object.__setattr__(self, "invalid_key", str(self.invalid_key).strip())
        object.__setattr__(self, "missing_evidence", _text_tuple(self.missing_evidence))
        object.__setattr__(self, "allowed_probe_scope", _text_tuple(self.allowed_probe_scope))
        object.__setattr__(
            self,
            "evidence_types",
            tuple(item.upper() for item in _text_tuple(self.evidence_types)),
        )


@dataclass(frozen=True)
class PlanVerdict:
    approved: bool
    reason: str
    category: ErrorCategory
    signature: str
    new_evidence_ids: Tuple[str, ...] = ()
    global_invalid_key: str = ""
    missing_evidence: Tuple[str, ...] = ()
    allowed_probe_scope: Tuple[str, ...] = ()
    repair_contract: Optional[RepairContract] = None
