"""Deterministic assumption-aware plan review and invalidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Set, Tuple

from src.planning.models import (
    ErrorCategory,
    PlanProposal,
    PlanVerdict,
    RepairContract,
)


@dataclass(frozen=True)
class _Evidence:
    evidence_id: str
    type: str = ""
    scope: Tuple[str, ...] = ()


def _scope_tuple(value: Any) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        values = (value,)
    else:
        try:
            values = tuple(value)
        except TypeError:
            values = (value,)
    return tuple(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))


def _evidence_from_mapping(value: Mapping[str, Any], fallback_id: str = "") -> _Evidence:
    evidence_id = str(
        value.get("id", value.get("ref", value.get("evidence_id", fallback_id)))
    ).strip()
    scopes = list(_scope_tuple(value.get("scope", value.get("scopes"))))
    for key in ("branch_id", "repo_revision", "path", "task_id"):
        item = str(value.get(key, "")).strip()
        if item:
            scopes.append(item)
    return _Evidence(
        evidence_id=evidence_id,
        type=str(value.get("type", value.get("evidence_type", ""))).strip().upper(),
        scope=tuple(dict.fromkeys(scopes)),
    )


def _evidence_catalog(
    values: Iterable[Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, _Evidence]:
    if isinstance(values, (str, Mapping)):
        values = (values,)
    catalog: Dict[str, _Evidence] = {}
    for value in values or ():
        if isinstance(value, Mapping):
            if any(key in value for key in ("id", "ref", "evidence_id")):
                evidence = _evidence_from_mapping(value)
                if evidence.evidence_id:
                    catalog[evidence.evidence_id] = evidence
                continue
            for evidence_id, details in value.items():
                if isinstance(details, Mapping):
                    evidence = _evidence_from_mapping(details, str(evidence_id))
                else:
                    evidence = _Evidence(str(evidence_id).strip())
                if evidence.evidence_id:
                    catalog[evidence.evidence_id] = evidence
            continue
        evidence_id = str(value).strip()
        if evidence_id:
            catalog[evidence_id] = _Evidence(evidence_id)

    for evidence_id, details in (metadata or {}).items():
        if isinstance(details, Mapping):
            evidence = _evidence_from_mapping(details, str(evidence_id))
            if evidence.evidence_id:
                catalog[evidence.evidence_id] = evidence
    return catalog


def _evidence_set(values: Iterable[Any]) -> Set[str]:
    return set(_evidence_catalog(values))


def _result_value(result: Any, *keys: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        for key in keys:
            if key in result:
                return result[key]
        return default
    for key in keys:
        if hasattr(result, key):
            return getattr(result, key)
    return default


def _execution_succeeded(result: Any) -> bool:
    if isinstance(result, bool):
        return result
    explicit = _result_value(result, "execution_success", "executed_successfully", "success")
    if explicit is not None:
        return bool(explicit)
    status = str(_result_value(result, "status", default="")).strip().lower()
    return status in {"ok", "passed", "success", "succeeded", "done"}


def _criteria_satisfied(proposal: PlanProposal, result: Any) -> bool:
    value = _result_value(result, "success_criteria_met", "criteria_met")
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        observed = {value.strip()}
    else:
        try:
            observed = {str(item).strip() for item in value}
        except TypeError:
            return bool(value)
    return set(proposal.success_criteria).issubset(observed)


@dataclass(frozen=True)
class _InvalidPlan:
    evidence_ids: frozenset[str]
    category: ErrorCategory
    reason: str
    contract: RepairContract
    signatures: frozenset[str]


class PlanRegulator:
    """Review plans and prevent invalid semantic plans from silently recurring.

    The regulator has no I/O and no probabilistic component. A conservative
    proposal must ground every non-probe critical assumption in currently
    available evidence. Either direction may carry an unsupported assumption
    only as an explicit bounded read-only probe. Both branches must state
    expected evidence and success criteria.
    """

    def __init__(self) -> None:
        self._invalid: Dict[str, _InvalidPlan] = {}
        self._review_evidence: Dict[str, frozenset[str]] = {}

    @property
    def invalid_signatures(self) -> Tuple[str, ...]:
        return tuple(sorted({sig for item in self._invalid.values() for sig in item.signatures}))

    @property
    def invalid_keys(self) -> Tuple[str, ...]:
        """Branch-agnostic feasibility keys currently held invalid."""

        return tuple(sorted(self._invalid))

    def review(
        self,
        proposal: PlanProposal,
        available_evidence_ids: Iterable[Any],
        *,
        evidence_metadata: Optional[Mapping[str, Any]] = None,
    ) -> PlanVerdict:
        catalog = _evidence_catalog(available_evidence_ids, evidence_metadata)
        available = set(catalog)

        invalid = self._invalid.get(proposal.global_invalid_key)
        if invalid is not None:
            new_since_invalidation = tuple(
                evidence
                for evidence_id, evidence in catalog.items()
                if evidence_id not in invalid.evidence_ids
            )
            if not self._matches_repair_contract(invalid.contract, new_since_invalidation):
                self._invalid[proposal.global_invalid_key] = _InvalidPlan(
                    evidence_ids=invalid.evidence_ids,
                    category=invalid.category,
                    reason=invalid.reason,
                    contract=invalid.contract,
                    signatures=frozenset((*invalid.signatures, proposal.signature)),
                )
                return self._verdict(
                    proposal,
                    False,
                    "plan feasibility was previously invalidated and no repair-contract "
                    "evidence is available",
                    ErrorCategory.PLAN_ERROR,
                    contract=invalid.contract,
                )

        if not proposal.objective:
            return self._reject_plan(proposal, available, "objective is required")
        if not proposal.expected_evidence:
            return self._reject_plan(proposal, available, "expected_evidence is required")
        if not proposal.success_criteria:
            return self._reject_plan(proposal, available, "success_criteria is required")
        if not proposal.context_version:
            return self._reject_model(proposal, available, "context_version is required")

        unavailable = set(proposal.evidence_ids).difference(available)
        if unavailable:
            missing = ", ".join(sorted(unavailable))
            return self._reject_model(
                proposal,
                available,
                f"plan cites unavailable evidence: {missing}",
                missing_evidence=unavailable,
            )

        unsupported_probe = []
        unsupported_nonprobe = []
        missing_evidence: Set[str] = set()
        proposal_support = set(proposal.evidence_ids).intersection(available)
        for assumption in proposal.assumptions:
            if not assumption.critical:
                continue
            claimed_support = set(assumption.evidence_ids).intersection(available)
            has_support = bool(claimed_support)
            if not assumption.evidence_ids:
                has_support = bool(proposal_support)
            if not has_support:
                missing_evidence.update(assumption.evidence_ids or (assumption.claim,))
                if assumption.probe:
                    unsupported_probe.append(assumption.claim)
                else:
                    unsupported_nonprobe.append(assumption.claim)

        if unsupported_nonprobe:
            return self._reject_plan(
                proposal,
                available,
                "plan has unsupported non-probe critical assumptions: "
                + "; ".join(sorted(unsupported_nonprobe)),
                missing_evidence=missing_evidence,
            )

        if unsupported_probe and not proposal.is_bounded_read_only_probe:
            return self._reject_plan(
                proposal,
                available,
                "unsupported probe assumptions require an explicit bounded read-only probe_scope: "
                + "; ".join(sorted(unsupported_probe)),
                missing_evidence=missing_evidence,
            )

        # Branch direction affects ranking, not the validity rule. Unsupported
        # premises are executable only as an explicit bounded read-only probe.
        self._review_evidence[proposal.signature] = frozenset(available)
        reason = "approved"
        if unsupported_probe:
            reason = "approved bounded read-only probe for unsupported assumptions"
        return self._verdict(
            proposal,
            True,
            reason,
            ErrorCategory.APPROVED,
        )

    def observe_result(
        self,
        proposal: PlanProposal,
        result: Any,
        context_version_after: Any,
        available_evidence_ids: Iterable[Any],
    ) -> PlanVerdict:
        """Classify execution, model, and latent plan failures.

        A successful action is not considered a successful plan unless it also
        produces evidence progress and explicitly satisfies the declared success
        criteria. Context drift without new evidence is a model error because
        the plan can no longer explain the state change.
        """

        available_after = _evidence_set(available_evidence_ids)
        before = set(self._review_evidence.get(proposal.signature, proposal.evidence_ids))
        new_evidence = available_after.difference(before)

        if not _execution_succeeded(result):
            return self._verdict(
                proposal,
                False,
                "plan action did not execute successfully",
                ErrorCategory.EXECUTION_ERROR,
                new_evidence,
            )

        missing_prior_evidence = set(proposal.evidence_ids).difference(available_after)
        if missing_prior_evidence:
            return self._invalidate(
                proposal,
                available_after,
                ErrorCategory.MODEL_ERROR,
                "supporting evidence was retracted or is no longer visible: "
                + ", ".join(sorted(missing_prior_evidence)),
                new_evidence,
                missing_evidence=missing_prior_evidence,
            )

        model_consistent = bool(
            _result_value(result, "model_consistent", "context_consistent", default=True)
        )
        if not model_consistent:
            return self._invalidate(
                proposal,
                available_after,
                ErrorCategory.MODEL_ERROR,
                "observed state contradicts the plan model",
                new_evidence,
                missing_evidence=proposal.expected_evidence,
            )

        context_changed = str(context_version_after).strip() != proposal.context_version
        if context_changed and not new_evidence:
            return self._invalidate(
                proposal,
                available_after,
                ErrorCategory.MODEL_ERROR,
                "context changed without new evidence explaining the change",
                new_evidence,
                missing_evidence=proposal.expected_evidence,
            )

        if proposal.expected_evidence and not new_evidence:
            return self._invalidate(
                proposal,
                available_after,
                ErrorCategory.PLAN_ERROR,
                "execution succeeded but produced none of the expected evidence progress",
                new_evidence,
                missing_evidence=proposal.expected_evidence,
            )

        if not _criteria_satisfied(proposal, result):
            return self._invalidate(
                proposal,
                available_after,
                ErrorCategory.PLAN_ERROR,
                "execution succeeded but the declared success criteria were not established",
                new_evidence,
                missing_evidence=proposal.expected_evidence,
            )

        return self._verdict(
            proposal,
            True,
            "execution, evidence progress, and success criteria verified",
            ErrorCategory.APPROVED,
            new_evidence,
        )

    def _reject_plan(
        self,
        proposal: PlanProposal,
        evidence_ids: Set[str],
        reason: str,
        *,
        missing_evidence: Iterable[str] = (),
    ) -> PlanVerdict:
        return self._invalidate(
            proposal,
            evidence_ids,
            ErrorCategory.PLAN_ERROR,
            reason,
            (),
            missing_evidence=missing_evidence,
        )

    def _reject_model(
        self,
        proposal: PlanProposal,
        evidence_ids: Set[str],
        reason: str,
        *,
        missing_evidence: Iterable[str] = (),
    ) -> PlanVerdict:
        return self._invalidate(
            proposal,
            evidence_ids,
            ErrorCategory.MODEL_ERROR,
            reason,
            (),
            missing_evidence=missing_evidence,
        )

    def _invalidate(
        self,
        proposal: PlanProposal,
        evidence_ids: Iterable[str],
        category: ErrorCategory,
        reason: str,
        new_evidence_ids: Iterable[str],
        *,
        missing_evidence: Iterable[str] = (),
    ) -> PlanVerdict:
        evidence = frozenset(_evidence_set(evidence_ids))
        previous = self._invalid.get(proposal.global_invalid_key)
        if previous is not None:
            evidence = frozenset(set(previous.evidence_ids).union(evidence))
        contract = self._repair_contract(proposal, missing_evidence)
        signatures = frozenset((proposal.signature,))
        if previous is not None:
            signatures = frozenset((*previous.signatures, proposal.signature))
        self._invalid[proposal.global_invalid_key] = _InvalidPlan(
            evidence,
            category,
            reason,
            contract,
            signatures,
        )
        return self._verdict(
            proposal,
            False,
            reason,
            category,
            new_evidence_ids,
            contract=contract,
        )

    @staticmethod
    def _repair_contract(
        proposal: PlanProposal,
        missing_evidence: Iterable[str],
    ) -> RepairContract:
        return RepairContract(
            invalid_key=proposal.global_invalid_key,
            missing_evidence=tuple(sorted(_evidence_set(missing_evidence))),
            allowed_probe_scope=proposal.probe_scope or proposal.expected_evidence,
        )

    @staticmethod
    def _matches_repair_contract(
        contract: RepairContract,
        evidence: Iterable[_Evidence],
    ) -> bool:
        required_ids = set(contract.missing_evidence)
        required_types = set(contract.evidence_types)
        required_scope = set(contract.allowed_probe_scope)
        for item in evidence:
            if item.evidence_id in required_ids:
                return True
            if not item.type or item.type not in required_types:
                continue
            if required_scope and required_scope.isdisjoint(item.scope):
                continue
            return True
        return False

    @staticmethod
    def _verdict(
        proposal: PlanProposal,
        approved: bool,
        reason: str,
        category: ErrorCategory,
        new_evidence_ids: Iterable[str] = (),
        *,
        contract: Optional[RepairContract] = None,
    ) -> PlanVerdict:
        return PlanVerdict(
            approved=approved,
            reason=reason,
            category=category,
            signature=proposal.signature,
            new_evidence_ids=tuple(sorted(_evidence_set(new_evidence_ids))),
            global_invalid_key=proposal.global_invalid_key,
            missing_evidence=contract.missing_evidence if contract else (),
            allowed_probe_scope=contract.allowed_probe_scope if contract else (),
            repair_contract=contract,
        )
