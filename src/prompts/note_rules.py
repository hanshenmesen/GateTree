_PATCH_SUMMARY_TIMING_RULES = """- PATCH_SUMMARY is valid only after a post-edit verification result is already
  visible in Current Observation; never emit it on the edit turn.
"""

def build_note_rules_block(patch_summary_timing_rule_enabled: bool = True) -> str:
    timing_rules = _PATCH_SUMMARY_TIMING_RULES if patch_summary_timing_rule_enabled else ""
    return f"""The Gate records commands, edits, failures, verification, and handoffs.
Omit NOTE unless it adds meaning.

NOTE entries are one line: <TYPE> <content>. Allowed TYPE values:
- FACT: objective discovery; TRIED: meaningful attempted approach.
- OBSERVED: empirical result; FAIL: failed approach plus reason.
- CLAIM: a new target/hypothesis before expensive work; at most 2 per delegation.
- PATCH_SUMMARY: emit once after applying and verifying a candidate patch, using:
  files=<paths> | idea=<change> | evidence=R1:<exact command/result>; R2:<exact command/result> | covered=R1,R2 | remaining=<requirement IDs or none> | risk=<known risk>
  Preserve every checklist R-number; otherwise use short stable requirement labels.
{timing_rules.rstrip()}
- FACT/TRIED/OBSERVED/FAIL/CLAIM <=100 chars; PATCH_SUMMARY <=600 chars.
- Use current evidence only. Keep hypotheses in CLAIM. Emit 0-3 entries per turn."""

NOTE_RULES_BLOCK = build_note_rules_block(False)
