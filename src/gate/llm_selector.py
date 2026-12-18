"""Semantic LLM policy for role-specific Gate context selection.

The selector never owns evidence admission.  It only ranks record identifiers
that have already passed the deterministic Gate's branch, revision, audience,
and leakage checks.  Its output is validated again before a capsule is
rendered, so a model cannot invent or smuggle records into another branch.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .models import MemoryRecord


@dataclass(frozen=True)
class LLMSelection:
    records: tuple[MemoryRecord, ...]
    budget_tokens: int
    cache_hit: bool = False
    fallback_reason: Optional[str] = None
    selection_reason: Optional[str] = None


class LLMGateSelector:
    """Use an injected async LLM to select safe Gate record IDs."""

    def __init__(
        self,
        llm: Any,
        *,
        min_budget_tokens: int = 2048,
        max_budget_tokens: int = 16384,
        completion_tokens: int = 2048,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.llm = llm
        self.min_budget_tokens = max(1, int(min_budget_tokens))
        self.max_budget_tokens = max(
            self.min_budget_tokens, int(max_budget_tokens)
        )
        self.completion_tokens = max(64, int(completion_tokens))
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self._cache: dict[tuple[Any, ...], tuple[tuple[str, ...], int]] = {}
        self.call_count = 0
        self.cache_hits = 0
        self.fallback_count = 0

    @staticmethod
    def _parse_response(text: Any) -> Optional[tuple[list[str], Optional[int]]]:
        raw = str(text or "").strip()
        if not raw:
            return None
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end < start:
            return None
        try:
            payload = json.loads(raw[start : end + 1])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        selected = payload.get("selected_ids")
        if not isinstance(selected, list):
            return None
        budget = payload.get("budget_tokens")
        try:
            parsed_budget = int(budget) if budget is not None else None
        except (TypeError, ValueError):
            parsed_budget = None
        return [str(item) for item in selected], parsed_budget

    @staticmethod
    def _record_tokens(record: MemoryRecord, formatter) -> int:
        return (len(formatter(record)) + 4) // 4

    @staticmethod
    def _fallback(
        records: Sequence[MemoryRecord],
        *,
        budget_tokens: int,
        formatter,
        reason: str,
    ) -> LLMSelection:
        kept: list[MemoryRecord] = []
        used = 0
        for record in records:
            size = LLMGateSelector._record_tokens(record, formatter)
            if used + size > budget_tokens:
                continue
            kept.append(record)
            used += size
        return LLMSelection(
            records=tuple(kept),
            budget_tokens=budget_tokens,
            fallback_reason=reason,
        )

    async def select(
        self,
        records: Sequence[MemoryRecord],
        *,
        current_task: Optional[str],
        role: str,
        phase: str,
        branch_id: Optional[str],
        repo_revision: Optional[str],
        gate_version: int,
        window_tokens: int,
        formatter,
    ) -> LLMSelection:
        ceiling = min(max(0, int(window_tokens)), self.max_budget_tokens)
        if not records or ceiling <= 0:
            return LLMSelection(records=(), budget_tokens=ceiling)

        # There is no semantic choice to make when deterministic admission
        # leaves one record. Keep Gate as an LLM policy at ambiguous routing
        # points without paying for a classifier call that cannot change the
        # ordering.
        if len(records) == 1:
            record = records[0]
            size = self._record_tokens(record, formatter)
            return LLMSelection(
                records=(record,) if size <= ceiling else (),
                budget_tokens=ceiling,
                selection_reason="single_safe_candidate",
            )

        cache_key = (
            str(branch_id or "global"),
            str(role),
            str(phase),
            str(repo_revision or "unknown"),
            int(ceiling),
            str(current_task or ""),
            tuple(record.record_id for record in records),
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            selected_ids, budget = cached
            by_id = {record.record_id: record for record in records}
            return LLMSelection(
                records=tuple(by_id[item] for item in selected_ids if item in by_id),
                budget_tokens=budget,
                cache_hit=True,
            )

        entries = []
        for record in records:
            entries.append({
                "id": record.record_id,
                "type": record.type,
                "branch": record.branch_id,
                "priority": record.priority,
                "producer_role": record.producer_role,
                "message_kind": record.message_kind,
                "evidence_ids": list(record.evidence_refs),
                "content": record.content,
            })
        floor = min(ceiling, self.min_budget_tokens)
        prompt = (
            "You are the semantic context-routing Gate for a software-engineering "
            "agent. The records below already passed deterministic security, branch, "
            "revision, audience, and evidence checks. Select the smallest sufficient "
            "set for the current recipient. Prefer verified, current, complementary "
            "evidence; retain failures that prevent repeated mistakes; remove redundant "
            "or low-value history. Never solve the task, rewrite evidence, or invent IDs. "
            "Return JSON only with schema: "
            '{"selected_ids":["existing-id"],"budget_tokens":1234}. '
            f"budget_tokens must be between {floor} and {ceiling}; selected_ids may be "
            "empty only when none of the records helps.\n\n"
            f"TASK\n{str(current_task or '')}\n\n"
            f"RECIPIENT\nrole={role} phase={phase} branch={branch_id or 'global'} "
            f"repo_revision={repo_revision or 'unknown'}\n\n"
            "SAFE CANDIDATE RECORDS\n"
            + json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
        )

        try:
            self.call_count += 1
            request = self.llm(
                prompt,
                max_tokens=self.completion_tokens,
                role_override="GateAgent",
            )
            response = (
                await asyncio.wait_for(request, timeout=self.timeout_seconds)
                if self.timeout_seconds > 0
                else await request
            )
            parsed = self._parse_response(response)
            if parsed is None:
                raise ValueError("Gate LLM returned invalid JSON selection")
            ranked_ids, requested_budget = parsed
            budget = ceiling if requested_budget is None else requested_budget
            budget = min(ceiling, max(floor, int(budget)))
            by_id = {record.record_id: record for record in records}
            unknown_ids = [record_id for record_id in ranked_ids if record_id not in by_id]
            if unknown_ids:
                raise ValueError(
                    "Gate LLM returned unknown record IDs: " + ", ".join(unknown_ids[:3])
                )
            valid_ids: list[str] = []
            for record_id in ranked_ids:
                if record_id in by_id and record_id not in valid_ids:
                    valid_ids.append(record_id)

            # Planner-to-Worker handoffs are execution contracts, not optional
            # background memory.  Preserve them even when the selector misses one.
            anchors = [
                record.record_id
                for record in records
                if record.message_kind == "plan_handoff"
            ]
            ordered_ids = list(dict.fromkeys((*anchors, *valid_ids)))
            kept: list[MemoryRecord] = []
            used = 0
            for record_id in ordered_ids:
                record = by_id[record_id]
                size = self._record_tokens(record, formatter)
                if used + size > budget:
                    continue
                kept.append(record)
                used += size
            self._cache[cache_key] = (
                tuple(record.record_id for record in kept),
                budget,
            )
            return LLMSelection(records=tuple(kept), budget_tokens=budget)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.fallback_count += 1
            return self._fallback(
                records,
                budget_tokens=ceiling,
                formatter=formatter,
                reason=f"{type(exc).__name__}: {exc}",
            )
