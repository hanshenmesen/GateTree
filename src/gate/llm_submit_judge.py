"""Conservative LLM review for automatic submission decisions."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional


_DECISIONS = {"CONTINUE", "VERIFY", "SUBMIT"}


@dataclass(frozen=True)
class LLMSubmitJudgment:
    decision: str
    reason: str
    missing_requirements: tuple[str, ...] = ()
    risks: tuple[str, ...] = ()
    suggested_checks: tuple[str, ...] = ()
    cache_hit: bool = False
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reason": self.reason,
            "missing_requirements": list(self.missing_requirements),
            "risks": list(self.risks),
            "suggested_checks": list(self.suggested_checks),
            "cache_hit": self.cache_hit,
            "fallback_reason": self.fallback_reason,
        }


class LLMSubmitJudge:
    """Ask an injected Gate LLM whether a verified candidate should auto-submit.

    Deterministic patch and verification checks remain authoritative.  This
    reviewer is deliberately one-way conservative: failures and malformed
    responses fall back to VERIFY and can never authorize submission.
    """

    def __init__(
        self,
        llm: Any,
        *,
        completion_tokens: int = 1024,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.llm = llm
        self.completion_tokens = max(128, int(completion_tokens))
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self._cache: dict[tuple[str, ...], LLMSubmitJudgment] = {}
        self.call_count = 0
        self.cache_hits = 0
        self.fallback_count = 0

    @staticmethod
    def _strings(value: Any) -> tuple[str, ...]:
        if not isinstance(value, list):
            return ()
        return tuple(str(item).strip() for item in value if str(item).strip())

    @classmethod
    def _parse_response(cls, text: Any) -> Optional[LLMSubmitJudgment]:
        raw = str(text or "").strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end < start:
            return None
        try:
            payload = json.loads(raw[start : end + 1])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        decision = str(payload.get("decision") or "").strip().upper()
        reason = str(payload.get("reason") or "").strip()
        if decision not in _DECISIONS or not reason:
            return None
        return LLMSubmitJudgment(
            decision=decision,
            reason=reason,
            missing_requirements=cls._strings(payload.get("missing_requirements")),
            risks=cls._strings(payload.get("risks")),
            suggested_checks=cls._strings(payload.get("suggested_checks")),
        )

    @staticmethod
    def _fallback(reason: str) -> LLMSubmitJudgment:
        return LLMSubmitJudgment(
            decision="VERIFY",
            reason="Automatic submission withheld because Gate review was unavailable.",
            suggested_checks=("Run or inspect current-revision behavioral verification.",),
            fallback_reason=reason,
        )

    async def judge(
        self,
        *,
        current_task: str,
        branch_id: str,
        patch: Mapping[str, Any],
        finish_result: Mapping[str, Any],
        execution_evidence: Mapping[str, Any],
    ) -> LLMSubmitJudgment:
        artifact = str(
            patch.get("artifact_fingerprint")
            or patch.get("repo_revision")
            or execution_evidence.get("artifact_fingerprint")
            or "unknown"
        )
        evidence_fingerprint = json.dumps(
            {
                "finish": finish_result,
                "evidence": execution_evidence,
                "patch": patch,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        cache_key = (str(branch_id), artifact, evidence_fingerprint)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return replace(cached, cache_hit=True)

        prompt = (
            "You are the final submission Gate for a software-engineering agent. "
            "Deterministic patch inspection and all available execution evidence are "
            "included below. Decide whether the evidence "
            "semantically supports every requested behavior. Choose SUBMIT only when "
            "all requirements are implemented and the executed checks are relevant "
            "enough to make submission safer than further work. Choose VERIFY when "
            "implementation may be complete but evidence is weak or indirect. Choose "
            "CONTINUE when implementation is incomplete or risky. Do not solve the "
            "task and do not invent evidence. Requirement-ID coverage fields are "
            "bookkeeping hints, not hard truth: distinguish a missing textual mapping "
            "from genuinely missing behavior by inspecting the patch summary, commands, "
            "and results. Evidence does not have to come from the project's native test "
            "suite: a focused custom reproduction is strong evidence when its executed "
            "assertions directly cover the requested behaviors, especially alongside a "
            "passing compile or type check. Do not demand broad or project-native tests "
            "merely because they would be ideal; request them only when they test a "
            "material integration risk left open by the focused evidence. Prefer SUBMIT "
            "over VERIFY when a minimal patch has direct passing behavioral coverage and "
            "no concrete unresolved failure. Return JSON only with schema: "
            '{"decision":"CONTINUE|VERIFY|SUBMIT","reason":"...",'
            '"missing_requirements":[],"risks":[],"suggested_checks":[]}.'
            "\n\nTASK\n"
            + str(current_task or "")
            + "\n\nCANDIDATE\n"
            + json.dumps(
                {
                    "branch_id": branch_id,
                    "finish_result": finish_result,
                    "execution_evidence": execution_evidence,
                    "patch": patch,
                },
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            )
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
            judgment = self._parse_response(response)
            if judgment is None:
                raise ValueError("Gate LLM returned an invalid submit judgment")
            self._cache[cache_key] = judgment
            return judgment
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.fallback_count += 1
            return self._fallback(f"{type(exc).__name__}: {exc}")
