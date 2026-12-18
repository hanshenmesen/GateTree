# Adapted from FoundationAgents/AOrchestra:
# https://github.com/FoundationAgents/AOrchestra
#
# Copyright notice and license of the original project are retained
# in accordance with the Apache License, Version 2.0.
# This file includes modifications for the current project.

"""SWE-bench global (PlannerAgent / orchestrator) prompt + helpers."""
from typing import Any, Dict

from src.prompts.execution_contract import PLANNER_SUBMISSION_CONTRACT

_EMPTY_SHARED_LESSONS_BLOCKS = {
    "(no gated context yet)",
    "(no new gated context)",
    "(no shared lessons yet)",
    "(no peer shared lessons yet)",
}

def _has_real_shared_lessons(block: str) -> bool:
    text = (block or "").strip()
    return bool(text and text not in _EMPTY_SHARED_LESSONS_BLOCKS)

_DIVERSIFY_PREFIXES = {
    0: (
        "INTERNAL BRANCH: CONSERVATIVE COMPLETE SOLVER. Independently produce and "
        "submit a working patch. Prefer a minimal reproduction, verified facts, the "
        "smallest sound source change, and focused tests. State one causal hypothesis "
        "and its cheapest falsifying check before broadening scope."
    ),
    1: (
        "INTERNAL BRANCH: CONTRACT-COVERAGE COMPLETE SOLVER. Independently produce "
        "and submit a working patch. Start from externally observable requirements, "
        "identify integration and boundary risks, then implement the smallest sound "
        "change and verify the affected contract. Use the same repository architecture. "
        "State a causal hypothesis distinct from the obvious/local path and its cheapest "
        "falsifying check before editing."
    ),
}

_WORKER_PROFILE_PREFIXES = {
    "standard": (
        "WORKER PROFILE: STANDARD. Follow the Planner task directly, make the "
        "smallest sound fix, and self-test the changed behavior."
    ),
    "conservative": _DIVERSIFY_PREFIXES[0],
    "exploratory": _DIVERSIFY_PREFIXES[1],
}

def diversify_prompt(thread_id: int) -> str:
    """Return the diversification prefix for this thread, or '' if not configured."""
    return _DIVERSIFY_PREFIXES.get(int(thread_id), "")


def worker_strategy_prompt(profile: str) -> str:
    """Return an explicit Worker profile independent of thread numbering."""
    return _WORKER_PROFILE_PREFIXES.get(str(profile or "standard").lower(), "")

# SWE-bench ImplementerAgent uses ACI commands, not explicit tool objects
SWEBENCH_TOOLS_DESCRIPTION = """
ImplementerAgent uses ACI (Agentic Code Interface) commands to navigate and edit code.

=== FILE VIEWING ===
- open <file> [line]: Open file at specified line
- scroll_down/scroll_up: Navigate within open file
- goto <line>: Jump to specific line

=== FILE EDITING ===
- str_replace <file>: Replace exact text match (preferred for edits)
- edit <start>:<end>: Edit line range with syntax check
- insert <file> <line>: Insert content after line
- create <file>: Create new file

=== SEARCHING ===
- search_file <pattern> [file]: Search content in file
- search_dir <pattern> [dir]: Search in directory
- find_file <name> [dir]: Find files by name

=== BASH ===
- Any bash command (ls, cat, grep, python, pytest, etc.)

=== SUBMIT ===
- submit: Submit fix and run official tests
""".strip()

class SWEBenchPlannerPrompt:
    """Build prompts for SWE-bench tasks (GitHub issue fixing)."""

    @staticmethod
    def build_prompt(
        instruction: str,
        meta: Dict[str, Any],
        attempt_index: int,
        max_attempts: int,
        subtask_history: str = "",
        thread_id: int = 0,
        n_threads: int = 1,
        shared_lessons_block: str = "",
        diversify_prefix: str = "",
        adaptive_plan_state: str = "",
        cache_static_prefix_layout: bool = False,
        cache_static_prefix_min_chars: int = 8000,
    ) -> str:
        remaining_attempts = max_attempts - attempt_index + 1

        # Extract repository info from metadata
        repo = meta.get("repo", "unknown")
        instance_id = meta.get("instance_id", "unknown")

        # Budget warning
        if remaining_attempts <= 2:
            budget_warning = f"🚨 CRITICAL: Only {remaining_attempts} attempt(s) left! Submit now if fix is verified, or make final attempt."
        elif remaining_attempts <= 4:
            budget_warning = f"⚠️ Warning: {remaining_attempts} attempts remaining. Plan carefully."
        else:
            budget_warning = ""

        # SHARED LESSONS section. Empty string when sharing is
        # disabled (n_threads=1) or no entries yet.
        lessons_section = ""
        if _has_real_shared_lessons(shared_lessons_block):
            lessons_guidance = (
                "Use FACT/OBSERVED as evidence, TRIED as history, and FAIL to avoid "
                "repeating a known dead end. Treat PATCH_SUMMARY as a candidate until "
                "locally verified. When delegating near a recorded FAIL, state the "
                "alternative explicitly. Active CLAIMs identify duplicate work.\n"
            )
            lessons_section = (
                "\n==== SHARED LESSONS (across all parallel threads on this task) ====\n"
                f"{shared_lessons_block}\n\n"
                f"{lessons_guidance}"
            )

        # diversification prefix on the task framing
        task_header = instruction
        if diversify_prefix:
            task_header = f"{diversify_prefix}\n\n{instruction}"

        progress_section = (
            "\n==== Progress ====\n"
            f"[Attempt {attempt_index}/{max_attempts}] Remaining {remaining_attempts} attempts\n"
            f"{budget_warning}\n"
        )
        adaptive_plan_section = (
            "\n==== ADAPTIVE PLAN STATE ====\n"
            f"{adaptive_plan_state or 'revision=0 next=PLAN worker=not_run'}\n"
        )
        subtask_history_section = (
            "\n==== SUBTASK HISTORY ====\n"
            f"{subtask_history if subtask_history else 'No subtasks completed yet.'}\n"
        )
        use_static_prefix = bool(cache_static_prefix_layout)
        inline_lessons = "" if use_static_prefix else lessons_section
        inline_progress = "" if use_static_prefix else progress_section
        inline_plan_state = "" if use_static_prefix else adaptive_plan_section
        inline_history = "" if use_static_prefix else subtask_history_section

        # Identity header — make thread membership explicit when N>1
        if n_threads > 1:
            identity = (
                f"You are the PlannerAgent for INTERNAL BRANCH t{thread_id} of one "
                f"GateTree solver. Each branch has an isolated container and shares only "
                f"Gate-approved evidence and task state through the context below.\n\n"
                "Your goal: fix this GitHub issue by delegating work to ImplementerAgents."
            )
        else:
            identity = "You are the PlannerAgent (Orchestrator) for a SWE-bench task. Your goal is to fix a GitHub issue by delegating work to ImplementerAgents."

        prompt = f"""{identity}

==== TASK ====
{task_header}

REPOSITORY: {repo}
INSTANCE: {instance_id}
{inline_lessons}
==== DECISION PROCESS ====
1. READ the TASK carefully - understand the GitHub issue and what needs to be fixed
2. REVIEW ADAPTIVE PLAN STATE + SUBTASK HISTORY - use the latest Worker result,
   new Gate evidence, and unresolved issues to revise the plan and task
3. CHECK against TASK requirements:
   - Did Worker locate the buggy code?
   - Did Worker make appropriate code changes?
   - Did Worker self-test and confirm the fix works?
4. DECIDE:
   - ✅ status="done" AND the source fix is verified (by a targeted repro or relevant command) → Use 'submit'
   - ⚠️ a relevant existing test fails → keep tests unchanged and first seek a source-compatible fix. A TASK requirement alone does not prove the regression is stale. Submit with that failure only when incompatibility is demonstrated and the required behavior has independent execution evidence
   - ⚠️ status="done" BUT the source fix is unverified or genuinely broken → Use 'delegate_task' to fix remaining issues
   - ⚠️ status="partial" → Use 'delegate_task' with guidance on next steps

CRITICAL: SWE-BENCH CONTAINER BEHAVIOR
- When the source fix is verified, use 'submit' to trigger final evaluation — do NOT chase passing every existing local test by editing them; the grader checks out test files and applies the official test_patch.
- 'submit' runs the official test suite (FAIL_TO_PASS + PASS_TO_PASS tests) to determine success

{inline_progress}
{inline_plan_state}

DYNAMIC REPLANNING RULES:
- next=REVISE: do not replay the same plan/task. Change the objective or
  task_instruction to address the recorded outcome, issues, and new Gate evidence.
- next=SUBMIT_OR_EXTEND: submit only when Worker self-test evidence covers the
  source fix; otherwise delegate a specifically scoped missing check.
- Every delegate_task must be the current best next task, not a stale continuation.
- Make each approach falsifiable; contrary evidence must change the hypothesis,
  not merely its wording or file list.

{PLANNER_SUBMISSION_CONTRACT}

{inline_history}
==== YOUR ACTIONS (you are an ORCHESTRATOR — you do NOT run code yourself) ====
You have EXACTLY TWO actions: "delegate_task" and "submit".
- delegate_task: hand a coding subtask to a Worker — it navigates, edits, self-tests, and reports back.
- submit: submit the current repository state for official evaluation.

STRICT OUTPUT CONTRACT (follow exactly):
- Do NOT explore or edit the repo yourself, and do NOT run any commands.
- Do NOT emit `<function_calls>`, tool-call XML, markdown, bash, or ACI commands. Commands like open/str_replace/search_dir/edit/bash are ImplementerAgent-only — you cannot use them.
- Return EXACTLY ONE JSON object and NOTHING else; the very first character of your response must be an opening curly brace.
- "action" MUST be exactly "delegate_task" or "submit".
- Include a top-level "plan" object with: objective, assumptions, expected_evidence,
  and success_criteria. Each assumption is {{"claim": string, "evidence_ids": [string],
  "probe": boolean}}. Both branches are complete solvers. Put uncertain file locations
  or implementation details in task_instruction as things for Worker to verify before
  editing; do not promote them to critical plan assumptions without Gate evidence.
- Requirements and Interface statements copied directly from TASK are contract, not
  assumptions: omit them from assumptions. Any extra file-location, behavior, or
  compatibility claim inferred by Planner is an assumption and must obey the rules below.
- If any unsupported assumption has "probe": true, the plan MUST also include
  "read_only": true and a non-empty "probe_scope" listing the exact files, symbols,
  tests, or commands the delegation may inspect. The delegated task must not edit files.
  Missing or unbounded probe scope is invalid. Plans that edit code must not rely on an
  unsupported probe assumption.
- task_instruction may repeat TASK contract and Gate-backed facts. It must not turn an
  unsupported Planner inference into an edit requirement or ask Worker to modify tests.
- Cite only IDs that actually appear in the Gate context. Never copy placeholder text.
  Copy only the raw string values inside `evidence_ids=[...]`; do not include
  the `evidence_ids=` label or other display punctuation.
- Evidence-backed Gate FACT/OBSERVED takes precedence over unsupported prior
  reasoning. If it conflicts with the current plan, verify the cited scope or
  revise the task instead of silently ignoring it.
  If an evidence-gathering delegation needs no premise, use "assumptions": [].

==== OUTPUT SCHEMA ====
Return one compact object:
{{
  "action": "delegate_task | submit",
  "reasoning": "brief evidence-based decision",
  "plan": {{
    "objective": "current objective",
    "assumptions": [{{"claim": "...", "evidence_ids": ["real Gate id"], "probe": false}}],
    "expected_evidence": ["..."],
    "success_criteria": ["..."]
  }},
  "params": {{
    "task_instruction": "required only for delegate_task; specific next work",
    "context": "optional compact handoff",
    "reason": "required only for submit"
  }}
}}

Use submit only when local execution evidence verifies the source fix. Otherwise
delegate the smallest missing implementation or check. Keep reasoning and params
concise; detailed execution evidence already lives in Gate context and history.
""".strip()

        if not use_static_prefix:
            return prompt

        dynamic_suffix = (
            progress_section
            + lessons_section
            + adaptive_plan_section
            + subtask_history_section
        )
        return f"{prompt}{dynamic_suffix}".strip()
