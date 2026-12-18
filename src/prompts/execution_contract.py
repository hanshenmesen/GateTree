"""Benchmark-agnostic completion contracts shared by Planner and Worker prompts."""

WORKER_COMPLETION_CONTRACT = """=== COMPLETION CONTRACT ===
- Keep a short checklist of externally observable requirements through implementation
  and verification. Inspect direct consumers of changed shared interfaces or schemas.
- Before declaring done, leave a real patch and map every item to an actually run
  behavioral check. Add a boundary/negative check and, when relevant, an adjacent
  build/static/regression check. Run `git diff --check` when available; exclude
  generated, cache, editor, compiled, and conflict artifacts.
- For Gate-counted verification, run the test/build/static command directly, with
  only an optional leading `VAR=value`. Do not hide its exit status in `bash -c`,
  a pipe to `tail`, `; echo $?`, or `||`. For a custom temporary reproduction,
  run `verify <single focused command>` so Gate can record its exit status.
- Keep PATCH_SUMMARY under 600 characters and put bookkeeping first:
  `covered=... | remaining=... | evidence=... | risk=...`.
  If delegation has IDs (R1, R2, ...), report every ID, e.g.
  `covered=R1,R2 | evidence=R1:<command/result>; R2:<command/result>`.
  This must be a requirement-to-command mapping using current-revision evidence;
  predicted, skipped, irrelevant, or stale results do not count."""

PLANNER_SUBMISSION_CONTRACT = """SUBMISSION READINESS CONTRACT:
- Require a non-empty valid deliverable patch; generated/transient artifacts and
  diff-hygiene failures must be corrected before submission.
- Require current-revision execution evidence mapped to every externally observable
  requirement, plus a relevant boundary/negative case. A successful but unrelated
  command is not submission evidence.
- Preserve the requirement IDs attached to a delegation. Submit only when every ID
  is explicitly covered and mapped to an actually run behavioral command/result.
- Treat any unresolved check failure or stated unmet requirement as a replan signal.
- Replan from structured evidence: failure_type, failed_checks, invalid_files,
  requirements_remaining, blocker, and recommended_next_action. Do not replay an
  unchanged delegation after an incomplete or invalid result."""
