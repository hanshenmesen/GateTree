"""Deterministically turn execution results into high-signal Gate records."""
from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Mapping, Optional, Tuple


_EDIT_COMMANDS = {"create", "delete_lines", "edit", "insert", "str_replace"}
_QUIET_COMMANDS = {
    "find_file", "goto", "open", "scroll_down", "scroll_up", "search_dir",
    "search_file", "state", "view_file",
}
_DIRECT_TEST_RUNNERS = {
    "ava", "ctest", "jest", "mocha", "nox", "phpunit", "py.test", "pytest",
    "rspec", "tox", "vitest",
}
_DIRECT_STATIC_RUNNERS = {
    "clippy", "eslint", "flake8", "golangci-lint", "mypy", "pyright", "pylint",
    "ruff", "shellcheck", "stylelint", "tsc",
}
_NO_EXECUTION_FLAGS = {
    "--co", "--collect-only", "--dry-run", "--fixtures", "--fixtures-per-test",
    "--help", "--if-present", "--list", "--list-sessions", "--list-tests",
    "--listtests", "--markers", "--no-run", "--setup-plan", "--showconfig",
    "--trace-config", "--version", "-h",
}
_UNTRUSTED_SHELL_CONTROL_RE = re.compile(r"\|\||[;|\n]|(?<!&)&(?!&)")
_PYTHON_RE = re.compile(r"python(?:\d+(?:\.\d+)*)?$", re.IGNORECASE)
_PATH_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.@+-]+)+$")
_ZERO_TEST_RE = re.compile(
    r"\b(?:collected\s+0\s+items?|no\s+tests?\s+(?:were\s+)?(?:found|ran)|"
    r"no\s+tests?\s+to\s+run|ran\s+0\s+tests?|0\s+tests?\s+run|tests?\s+run:\s*0|"
    r"tests?:\s*0\s+total|tests?\s+are\s+skipped|all\s+tests?\s+skipped|no-source)\b"
    r"|\[no test files\]|\b0 passed\b.*\b0 failed\b",
    re.IGNORECASE,
)
_TEST_FAILURE_OUTPUT_RE = re.compile(
    r"(?:^|\n)\s*(?:---\s+FAIL:|FAIL(?:\s|$)|FAILED(?:\s|$)|BUILD FAIL(?:ED|URE)|"
    r"Test Panicked)|\b[1-9]\d*\s+(?:tests?\s+)?failed\b|\bFailures?:\s*[1-9]\d*\b|"
    r"\[build failed\]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ObservedRecord:
    type: str
    content: str
    key: str
    evidence: Mapping[str, str]
    audience: Tuple[str, ...]
    evidence_scope: Tuple[str, ...] = ()
    portable_across_revisions: bool = False
    message_kind: str = "execution_handoff"
    visibility: str = "branch"
    priority: int = 1


@dataclass(frozen=True)
class ObservationDecision:
    records: Tuple[ObservedRecord, ...] = ()
    ignored_reason: Optional[str] = None


def _compact(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _action_name(action: Any) -> str:
    return (
        str(action.get("action") or "unknown").strip().lower()
        if isinstance(action, Mapping) else "unknown"
    )


def _command(action: Any) -> str:
    if not isinstance(action, Mapping):
        return ""
    params = action.get("params")
    return str(params.get("command") or "").strip() if isinstance(params, Mapping) else ""


def _output(observation: Any) -> str:
    if isinstance(observation, Mapping):
        for key in ("output", "error", "message", "content"):
            if observation.get(key) not in (None, ""):
                return str(observation[key])
    return str(observation or "")


def _exit_code(observation: Any) -> Optional[int]:
    if not isinstance(observation, Mapping):
        return None
    value = observation.get("exit_code")
    if value is None:
        if observation.get("success") is True:
            return 0
        if observation.get("success") is False:
            return 1
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _evidence(action: Any, observation: Any) -> Mapping[str, str]:
    payload = (
        f"{_action_name(action)}\0{_command(action)}\0"
        f"{_exit_code(observation)}\0{_output(observation)}"
    )
    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()
    return {
        "id": f"execution:{digest[:16]}",
        "kind": "execution_result",
        "digest": digest,
        "excerpt": _compact(_output(observation), 1200),
    }


def _failed(action: Any, observation: Any, step_info: Any) -> bool:
    if _action_name(action) == "error":
        return True
    code = _exit_code(observation)
    if code is not None:
        return code != 0
    if isinstance(step_info, Mapping) and (step_info.get("error") or step_info.get("parse_error")):
        return True
    return bool(isinstance(observation, Mapping) and observation.get("error"))


def _basename(value: str) -> str:
    return value.rsplit("/", 1)[-1].lower()


def _verification_tokens(command: str) -> Tuple[str, ...]:
    """Return the command whose exit status is the shell's final status."""
    if not command or _UNTRUSTED_SHELL_CONTROL_RE.search(command):
        return ()
    final = re.split(r"\s*&&\s*", command.strip())[-1]
    try:
        tokens = shlex.split(final)
    except ValueError:
        return ()
    while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
        tokens.pop(0)
    if tokens and _basename(tokens[0]) == "env":
        tokens.pop(0)
        while tokens and (tokens[0].startswith("-") or "=" in tokens[0]):
            tokens.pop(0)
    if tokens and _basename(tokens[0]) in {"command", "sudo"}:
        tokens.pop(0)
    if tokens and _basename(tokens[0]) in {"timeout", "gtimeout"}:
        tokens.pop(0)
        while tokens and tokens[0].startswith("-"):
            tokens.pop(0)
        if tokens:
            tokens.pop(0)
    if len(tokens) >= 2 and _basename(tokens[0]) in {"pipenv", "poetry", "uv"}:
        if tokens[1].lower() == "run":
            tokens = tokens[2:]
    return tuple(tokens)


def verification_kind(command: str) -> str:
    """Classify an executed command as test/build/static/reproduction evidence.

    The classifier is intentionally language- and benchmark-agnostic. It only
    accepts commands whose exit status represents the check; shell pipelines or
    control operators remain untrusted unless the explicit ``verify`` wrapper is
    used.
    """
    tokens = _verification_tokens(command)
    if not tokens:
        return ""
    lowered = tuple(token.lower() for token in tokens)
    if "-V" in tokens[1:] or any(token in _NO_EXECUTION_FLAGS for token in lowered):
        return ""
    if any(
        token.startswith(("-dskiptests", "-dmaven.test.skip"))
        for token in lowered
    ):
        return ""
    head = _basename(tokens[0])
    if head == "verify":
        return "reproduction" if len(tokens) > 1 else ""
    if head in _DIRECT_TEST_RUNNERS:
        return "test" if not (head == "ctest" and "-n" in lowered) else ""
    if head in _DIRECT_STATIC_RUNNERS:
        if head == "ruff" and len(lowered) >= 2 and lowered[1] == "format":
            return "static" if "--check" in lowered else ""
        return "static"
    if _PYTHON_RE.fullmatch(head):
        if len(lowered) >= 3 and lowered[1:3] in {
            ("-m", "pytest"), ("-m", "unittest"),
        }:
            return "test"
        if len(lowered) >= 3 and lowered[1:3] in {
            ("-m", "compileall"), ("-m", "flake8"), ("-m", "mypy"),
            ("-m", "pylint"), ("-m", "pyright"), ("-m", "ruff"),
        }:
            return "static"
        return ""
    if head in {"npm", "yarn", "pnpm"}:
        args = lowered[1:]
        if args and (
            args[0] == "test"
            or len(args) >= 2 and args[0] == "run" and args[1].startswith("test")
        ):
            return "test"
        script = args[1] if len(args) >= 2 and args[0] == "run" else (args[0] if args else "")
        if script.startswith(("build", "compile")):
            return "build"
        if script.startswith(("lint", "check", "format:check", "typecheck", "type-check")):
            return "static"
        return ""
    if head == "npx":
        if len(lowered) < 2:
            return ""
        nested = _basename(tokens[1])
        if nested in _DIRECT_TEST_RUNNERS:
            return "test"
        if nested in _DIRECT_STATIC_RUNNERS:
            return "static"
        return ""
    if head == "cargo":
        if len(lowered) >= 2 and lowered[1] == "test":
            return "test"
        if len(lowered) >= 2 and lowered[1] in {"build", "check"}:
            return "build"
        if len(lowered) >= 2 and lowered[1] == "clippy":
            return "static"
        if len(lowered) >= 2 and lowered[1] == "fmt":
            return "static" if "--check" in lowered else ""
        return ""
    if head == "go":
        if len(lowered) >= 2 and lowered[1] == "test":
            return "test"
        if len(lowered) >= 2 and lowered[1] == "build":
            return "build"
        if len(lowered) >= 2 and lowered[1] == "vet":
            return "static"
        return ""
    if head in {"dotnet", "swift"} and len(lowered) >= 2:
        if lowered[1] == "test":
            return "test"
        if lowered[1] in {"build", "compile"}:
            return "build"
        return ""
    if head == "mix" and len(lowered) >= 2:
        if lowered[1] == "test":
            return "test"
        if lowered[1] == "compile":
            return "build"
        return ""
    if head in {"composer", "ant"} and len(lowered) >= 2:
        if lowered[1] == "test":
            return "test"
        if lowered[1] in {"build", "compile", "check"}:
            return "build"
        return ""
    if head in {"gradle", "gradlew", "mvn", "mvnw"}:
        if any(
            lowered[index] in {"-x", "--exclude-task"}
            and index + 1 < len(lowered)
            and lowered[index + 1].lstrip(":").endswith("test")
            for index in range(len(lowered))
        ):
            return ""
        if any(token == "test" or token.endswith(":test") for token in lowered[1:]):
            return "test"
        if any(
            token in {"build", "check", "compile", "package", "verify"}
            or token.endswith((":build", ":check", ":compile"))
            for token in lowered[1:]
        ):
            return "build"
        return ""
    if head in {"make", "gmake", "ninja"}:
        if any(token in {"clean", "install", "uninstall"} for token in lowered[1:]):
            return ""
        return "build"
    if head == "cmake" and "--build" in lowered:
        return "build"
    if head in {"bazel", "bazelisk", "buck", "buck2"} and len(lowered) >= 2:
        if lowered[1] == "test":
            return "test"
        if lowered[1] in {"build", "check"}:
            return "build"
    return ""


def _is_verification_command(command: str) -> bool:
    return bool(verification_kind(command))


def _masked_verification_prefix(command: str) -> str:
    """Return a leading test command whose status may be hidden by shell control."""
    if not command or not _UNTRUSTED_SHELL_CONTROL_RE.search(command):
        return ""
    # Remove ordinary stderr-to-stdout redirections before looking for the
    # first pipeline/control operator; otherwise the '&' in 2>&1 looks like a
    # background operator.
    sanitized = re.sub(r"\d*>\s*&\s*\d+", " ", command)
    match = _UNTRUSTED_SHELL_CONTROL_RE.search(sanitized)
    prefix = sanitized[:match.start()] if match is not None else sanitized
    prefix = " ".join(prefix.split())
    return prefix if _is_verification_command(prefix) else ""


def _is_masked_verification_failure(command: str, output: str) -> bool:
    return bool(
        _masked_verification_prefix(command)
        and _TEST_FAILURE_OUTPUT_RE.search(str(output or ""))
    )


def _verification_command_scope(command: str) -> str:
    tokens = _verification_tokens(command)
    if not tokens:
        return ""
    normalized = " ".join(tokens)
    digest = hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()
    return f"verification-command:{digest[:16]}"


def _evidence_scope(command: str, source_files: Tuple[str, ...]) -> Tuple[str, ...]:
    values = list(source_files)
    for token in _verification_tokens(command)[1:]:
        candidate = token.split("::", 1)[0].strip("'\"(),")
        if candidate.startswith("--") and "=" in candidate:
            candidate = candidate.split("=", 1)[1]
        if candidate.startswith("./"):
            candidate = candidate[2:]
        if _PATH_TOKEN_RE.match(candidate):
            values.append(candidate)

    scopes = []
    for value in values:
        normalized = str(value).replace("\\", "/").strip().strip("/")
        if not normalized or normalized in {".", ".."}:
            continue
        path = PurePosixPath(normalized)
        scopes.append(str(path))
        parent = path.parent
        while str(parent) not in {".", ""}:
            scopes.append(str(parent))
            parent = parent.parent
    return tuple(dict.fromkeys(scopes))


def verification_scope(command: str) -> Tuple[str, ...]:
    """Return ordered path scopes for a trusted verification command."""
    return _evidence_scope(command, ())


def _command_kind(action: Any) -> str:
    command = _command(action)
    head = command.split(maxsplit=1)[0].lower() if command else ""
    if _action_name(action) == "edit_file" or head in _EDIT_COMMANDS:
        return "edit"
    validation_kind = verification_kind(command)
    if validation_kind:
        return validation_kind
    if _action_name(action) == "view_file" or head in _QUIET_COMMANDS:
        return "navigation"
    return "command"


def observe_execution(
    action: Any,
    observation: Any,
    step_info: Any = None,
    *,
    source_files: Tuple[str, ...] = (),
) -> ObservationDecision:
    """Observe every result, publishing only failures, checks, edits, and handoffs."""
    action_name = _action_name(action)
    command_label = _compact(_command(action) or action_name, 52)
    output_tail = _compact(_output(observation), 38)
    evidence = _evidence(action, observation)
    kind = _command_kind(action)
    command = _command(action)
    masked_verification = _is_masked_verification_failure(
        command,
        _output(observation),
    )
    scope_command = _masked_verification_prefix(command) if masked_verification else command
    if masked_verification:
        kind = verification_kind(scope_command) or "test"
    is_validation = kind in {"test", "build", "static", "reproduction"}
    evidence_scope = _evidence_scope(scope_command, source_files)
    command_scope = _verification_command_scope(scope_command) if is_validation else ""
    if command_scope:
        evidence_scope = tuple(dict.fromkeys((*evidence_scope, command_scope)))

    if _failed(action, observation, step_info) or masked_verification:
        content = f"{command_label} failed"
        code = _exit_code(observation)
        if code is not None:
            content += f" (exit={code})"
        if masked_verification:
            content += " [shell status masked]"
        if output_tail:
            content += f": {output_tail}"
        return ObservationDecision(records=(ObservedRecord(
            type="FAIL",
            content=_compact(content, 100),
            key=f"auto-fail:{evidence['digest']}",
            evidence=evidence,
            audience=("worker", "implementer", "planner"),
            evidence_scope=evidence_scope,
            message_kind=(
                (
                    "regression_failure" if kind == "test"
                    else "validation_failure" if is_validation
                    else "execution_failure"
                )
            ),
            visibility="cross_branch" if is_validation else "branch",
            priority=3 if is_validation else 1,
        ),))

    if is_validation:
        if _ZERO_TEST_RE.search(_output(observation)):
            return ObservationDecision(ignored_reason="verification command ran no tests")
        content = f"{command_label} passed (exit=0)"
        if output_tail and output_tail != "Command ran successfully. No output.":
            content += f": {output_tail}"
        return ObservationDecision(records=(ObservedRecord(
            type="OBSERVED",
            content=_compact(content, 100),
            key=f"auto-verification:{evidence['digest']}",
            evidence=evidence,
            audience=("worker", "implementer", "planner"),
            evidence_scope=evidence_scope,
            message_kind="verification",
            visibility="cross_branch",
            priority=2,
        ),))

    if kind == "edit":
        files = ", ".join(source_files[:8])
        content = f"branch applied {command_label} successfully"
        if files:
            content += f"; source diffs: {files}"
        return ObservationDecision(records=(ObservedRecord(
            type="TRIED",
            content=_compact(content, 100),
            key=f"auto-edit:{evidence['digest']}",
            evidence=evidence,
            audience=("planner",),
            evidence_scope=evidence_scope,
        ),))

    if action_name == "finish":
        return ObservationDecision(records=(ObservedRecord(
            type="TRIED",
            content=_compact(f"implementer handoff: {output_tail}", 100),
            key=f"auto-finish:{evidence['digest']}",
            evidence=evidence,
            audience=("planner",),
            evidence_scope=evidence_scope,
        ),))

    if kind == "navigation":
        return ObservationDecision(ignored_reason="routine navigation succeeded")
    return ObservationDecision(ignored_reason="successful non-verification command")
