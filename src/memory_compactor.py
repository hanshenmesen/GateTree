"""
Deterministic memory compactor for SWE-bench ImplementerAgents.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

# Cross-language source paths commonly present in SWE-bench repositories.
_SOURCE_EXTENSIONS = (
    "bash", "c", "cc", "cfg", "cjs", "cpp", "cs", "css", "cxx", "go", "h",
    "hh", "hpp", "htm", "html", "ini", "java", "js", "json", "jsx", "kt",
    "kts", "less", "md", "mjs", "php", "proto", "py", "pyi", "rb", "rs",
    "scala", "scss", "sh", "sql", "svelte", "swift", "toml", "ts", "tsx",
    "vue", "xml", "yaml", "yml", "zsh",
)
_EXTENSION_PATTERN = "|".join(_SOURCE_EXTENSIONS)
_SOURCE_FILE_RE = re.compile(
    rf"(?<![A-Za-z0-9_])([A-Za-z0-9_@.+/\-]+\.(?:{_EXTENSION_PATTERN}))(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_SOURCE_LINE_RE = re.compile(
    rf"(?<![A-Za-z0-9_])([A-Za-z0-9_@.+/\-]+\.(?:{_EXTENSION_PATTERN})):(\d+)\b",
    re.IGNORECASE,
)
_ERROR_CLASS_RE = re.compile(r"\b([A-Z][A-Za-z]*(?:Error|Exception|Warning))\b")
_FAILED_MARKER_RE = re.compile(r"\b(?:FAILED|FAIL|raised|raises|threw|throws)\b", re.IGNORECASE)
_PASSED_MARKER_RE = re.compile(r"\b(?:PASSED|PASS|succeeded|succeeds|ok)\b", re.IGNORECASE)

_EDIT_PARAM_KEYS = ("file_path", "path", "target")
_EDIT_ACTION_NAMES = ("str_replace", "create", "edit", "insert", "delete_lines",
                     "write", "edit_file", "str_replace_editor")
_EDIT_COMMAND_VERBS = _EDIT_ACTION_NAMES
_FIRST_TOKEN_RE = re.compile(r"^([A-Za-z_]+)(?:\s+([^\s\n]+))?")

def _action_command(action: Any) -> str:
    """Extract the bash/command string from an action dict (best effort)."""
    if not isinstance(action, dict):
        return ""
    p = action.get("params") or {}
    if isinstance(p, dict):
        cmd = p.get("command") or ""
        if isinstance(cmd, str):
            return cmd.strip()
    return ""


def _is_source_path(value: str) -> bool:
    return _SOURCE_FILE_RE.fullmatch(str(value or "").strip("'\"")) is not None


def _looks_like_test_path(value: str) -> bool:
    normalized = str(value or "").replace("\\", "/").lower()
    parts = normalized.split("/")
    stem = parts[-1].rsplit(".", 1)[0]
    return (
        any(part in {"test", "tests", "testing", "spec", "specs"} for part in parts[:-1])
        or stem.startswith(("test_", "spec_"))
        or stem.endswith(("_test", "_tests", "_spec", ".test", ".spec"))
    )

def _record_text_blob(record: Dict[str, Any]) -> str:
    """Concatenate the searchable text of one record (action params,
    observation, raw_response). Used by the regex extractors so we
    don't have to special-case per-field."""
    parts: List[str] = []
    action = record.get("action") or {}
    if isinstance(action, dict):
        p = action.get("params") or {}
        if isinstance(p, dict):
            for v in p.values():
                if isinstance(v, str):
                    parts.append(v)
        # Notes embedded in action["notes"] (parsed PATCH_SUMMARY etc.)
        for note in (action.get("notes") or []):
            if isinstance(note, dict):
                t = note.get("type") or ""
                c = note.get("content") or ""
                if isinstance(t, str) and isinstance(c, str):
                    parts.append(f"{t} {c}")
    obs = record.get("observation")
    if isinstance(obs, str):
        parts.append(obs)
    elif isinstance(obs, dict):
        for v in obs.values():
            if isinstance(v, str):
                parts.append(v)
    raw = record.get("raw_response")
    if isinstance(raw, str):
        parts.append(raw)
    return "\n".join(parts)

def _extract_edited_files(records: List[Dict[str, Any]]) -> List[str]:
    """Source files touched by edit-style actions, in first-seen order."""
    seen: List[str] = []
    for r in records:
        action = r.get("action") or {}
        if not isinstance(action, dict):
            continue
        name = action.get("action", "")
        p = action.get("params") or {}
        if not isinstance(p, dict):
            continue

        # Shape 1: direct edit verb in action.action.
        if name in _EDIT_ACTION_NAMES:
            for key in _EDIT_PARAM_KEYS:
                v = p.get(key)
                clean = str(v or "").strip("'\"")
                if _is_source_path(clean) and clean not in seen:
                    seen.append(clean)
                    break
            continue

        cmd = p.get("command")
        if not isinstance(cmd, str):
            continue
        first_line = cmd.split("\n", 1)[0].strip()
        m = _FIRST_TOKEN_RE.match(first_line)
        if not m:
            continue
        verb = m.group(1)
        path = (m.group(2) or "").strip("'\"")
        if verb in _EDIT_COMMAND_VERBS and _is_source_path(path) and path not in seen:
            seen.append(path)
    return seen

def _extract_failing_tests(records: List[Dict[str, Any]]) -> List[str]:
    """Cross-language test paths near a failure marker."""
    found: List[str] = []
    for r in records:
        blob = _record_text_blob(r)
        if not blob:
            continue
        for tm in _SOURCE_FILE_RE.finditer(blob):
            tok = tm.group(1)
            if not _looks_like_test_path(tok):
                continue
            # Window check: a FAILED-like marker within 120 chars on either side.
            start, end = max(0, tm.start() - 120), min(len(blob), tm.end() + 120)
            if _FAILED_MARKER_RE.search(blob[start:end]) and tok not in found:
                found.append(tok)
    return found

def _extract_exception_names(records: List[Dict[str, Any]]) -> List[str]:
    """Distinct exception/error class names found in the records'
    observation/action text. Order = first occurrence."""
    seen: List[str] = []
    for r in records:
        blob = _record_text_blob(r)
        for m in _ERROR_CLASS_RE.finditer(blob):
            n = m.group(1)
            if n not in seen:
                seen.append(n)
    return seen

def _extract_line_refs(records: List[Dict[str, Any]], cap: int = 8) -> List[str]:
    """Cross-language `file.ext:NNN` references in first-seen order."""
    seen: List[str] = []
    for r in records:
        blob = _record_text_blob(r)
        for m in _SOURCE_LINE_RE.finditer(blob):
            tok = f"{m.group(1)}:{m.group(2)}"
            if tok not in seen:
                seen.append(tok)
                if len(seen) >= cap:
                    return seen
    return seen

def _extract_commands_run(records: List[Dict[str, Any]], cap: int = 8) -> List[str]:
    """Trim each command to ~80 chars; chronological order; capped."""
    out: List[str] = []
    for r in records:
        cmd = _action_command(r.get("action"))
        if cmd:
            short = cmd if len(cmd) <= 80 else (cmd[:77] + "...")
            out.append(short)
            if len(out) >= cap:
                break
    return out


def _extract_latest_patch_summary(records: List[Dict[str, Any]]) -> str:
    """Most recent PATCH_SUMMARY note embedded in action['notes'] (if
    parse_implementer_response carried one through). Empty string when none."""
    for r in reversed(records):
        action = r.get("action") or {}
        if not isinstance(action, dict):
            continue
        for note in (action.get("notes") or []):
            if isinstance(note, dict) and note.get("type") == "PATCH_SUMMARY":
                content = note.get("content")
                if isinstance(content, str) and content.strip():
                    return content.strip()
    return ""

def _extract_unresolved_risks(records: List[Dict[str, Any]]) -> List[str]:
    # Track first-failure index per exception class.
    first_fail_idx: Dict[str, int] = {}
    resolved: set = set()
    for idx, r in enumerate(records):
        blob = _record_text_blob(r)
        if not blob:
            continue
        # Mark exceptions first-seen in failure context.
        for m in _ERROR_CLASS_RE.finditer(blob):
            n = m.group(1)
            if n not in first_fail_idx:
                start, end = max(0, m.start() - 120), min(len(blob), m.end() + 120)
                if _FAILED_MARKER_RE.search(blob[start:end]):
                    first_fail_idx[n] = idx
        # Mark resolved if a later record has the exception name AND a
        # PASSED marker in its window.
        for name in list(first_fail_idx.keys()):
            if name in resolved:
                continue
            if first_fail_idx[name] >= idx:
                continue
            # name appears + passed marker nearby?
            for m in re.finditer(rf"\b{name}\b", blob):
                start, end = max(0, m.start() - 120), min(len(blob), m.end() + 120)
                if _PASSED_MARKER_RE.search(blob[start:end]):
                    resolved.add(name)
                    break
    return [n for n in first_fail_idx if n not in resolved]

def _parse_previous_list(previous_summary: str, label: str) -> List[str]:
    prefix = f"{label}:"
    for line in str(previous_summary or "").splitlines():
        if line.startswith(prefix):
            value = line[len(prefix):].strip()
            return [] if value in {"", "(none)"} else [item.strip() for item in value.split(",") if item.strip()]
    return []


def _parse_previous_findings(previous_summary: str) -> List[str]:
    prefix = "Key findings:"
    for line in str(previous_summary or "").splitlines():
        if line.startswith(prefix):
            value = line[len(prefix):].strip()
            return (
                []
                if value in {"", "(none)"}
                else [item.strip() for item in value.split(" || ") if item.strip()]
            )
    return []


def _extract_key_findings(records: List[Dict[str, Any]], cap: int = 6) -> List[str]:
    """Keep bounded semantic state that path/error regexes cannot represent."""
    findings: List[str] = []
    for record in records:
        candidates: List[Any] = [record.get("thinking")]
        observation = record.get("observation")
        if isinstance(observation, dict):
            candidates.extend(observation.get(key) for key in ("message", "output"))
        else:
            candidates.append(observation)
        for candidate in candidates:
            text = " ".join(str(candidate or "").split())
            if not text or text in {"None", "{}"}:
                continue
            text = text[:360].rstrip()
            if text not in findings:
                findings.append(text)
    return findings[-cap:]


def _merge_unique(previous: List[str], current: List[str], cap: int) -> List[str]:
    merged: List[str] = []
    for item in [*previous, *current]:
        if item and item not in merged:
            merged.append(item)
    return merged[-cap:]


def extract_structured_summary(
    records: List[Dict[str, Any]],
    *,
    previous_summary: str = "",
) -> str:
    """— Deterministic compactor entry point.

    Given a list of `Memory` records (each a dict with at least
    `action` / `observation` / `thinking` keys), produce a structured
    multi-line summary string. Pure-Python, zero LLM cost, fully
    deterministic. Returns a fixed-shape block so downstream readers
    (the ImplementerAgent's next prompt) can rely on the layout.

    Empty input → returns "" (skip the block entirely).
    """
    if not records:
        return ""

    edited_files = _merge_unique(
        _parse_previous_list(previous_summary, "Edited files"),
        _extract_edited_files(records),
        12,
    )
    failing_tests = _merge_unique(
        _parse_previous_list(previous_summary, "Failing tests"),
        _extract_failing_tests(records),
        12,
    )
    exception_names = _merge_unique(
        _parse_previous_list(previous_summary, "Exception classes seen"),
        _extract_exception_names(records),
        8,
    )
    line_refs = _merge_unique(
        _parse_previous_list(previous_summary, "Key line refs"),
        _extract_line_refs(records),
        12,
    )
    commands_run = _merge_unique(
        _parse_previous_list(previous_summary, "Commands tried (recent)"),
        _extract_commands_run(records),
        8,
    )
    latest_patch = _extract_latest_patch_summary(records)
    if not latest_patch:
        patch_prefix = "Latest PATCH_SUMMARY:"
        latest_patch = next(
            (
                line[len(patch_prefix):].strip()
                for line in str(previous_summary or "").splitlines()
                if line.startswith(patch_prefix)
            ),
            "",
        )
    unresolved = _merge_unique(
        _parse_previous_list(previous_summary, "Failure classes seen"),
        _extract_unresolved_risks(records),
        8,
    )
    key_findings = _merge_unique(
        _parse_previous_findings(previous_summary),
        _extract_key_findings(records),
        6,
    )

    any_signal = bool(
        edited_files or failing_tests or exception_names
        or line_refs or commands_run or latest_patch or unresolved or key_findings
    )
    if not any_signal:
        return (
            f"[Memory summary — no structured signals in "
            f"{len(records)} compressed steps]"
        )

    def _list_line(label: str, items: List[str]) -> str:
        if not items:
            return f"{label}: (none)"
        return f"{label}: {', '.join(items)}"

    lines: List[str] = [
        f"[Memory summary — deterministic extract from {len(records)} compressed steps]",
        _list_line("Edited files", edited_files),
        _list_line("Failing tests", failing_tests),
        _list_line("Exception classes seen", exception_names),
        _list_line("Key line refs", line_refs),
        _list_line("Commands tried (recent)", commands_run),
        _list_line("Failure classes seen", unresolved),
        "Key findings: " + (" || ".join(key_findings) if key_findings else "(none)"),
    ]
    if latest_patch:
        lines.append(f"Latest PATCH_SUMMARY: {latest_patch}")
    return "\n".join(lines)
