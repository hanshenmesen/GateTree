"""Deterministic, benchmark-agnostic repository patch inspection."""
from __future__ import annotations

import hashlib
import shlex
from typing import Any, Dict, List, Tuple

from src.common.path_policy import is_test_path


_GENERATED_OR_TRANSIENT_DIRS = {
    ".cache",
    ".coverage",
    ".doctrees",
    ".git",
    ".gradle",
    ".idea",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".vscode",
    "__pycache__",
    "_build",
    "build",
    "coverage",
    "dist",
    "node_modules",
    "target",
}
_GENERATED_OR_TRANSIENT_SUFFIXES = (
    ".class",
    ".doctree",
    ".o",
    ".obj",
    ".orig",
    ".pyc",
    ".pyo",
    ".rej",
    ".so",
    ".swp",
    ".tmp",
)
_GENERATED_OR_TRANSIENT_NAMES = {
    ".ds_store",
    "coverage.xml",
}


def repository_state_fingerprint_pipeline() -> str:
    """Return the canonical shell pipeline for the live artifact identity.

    The identity includes the base revision, tracked binary diff, untracked path
    list, and untracked content hashes. Gate observations and submit-time checks
    share this exact algorithm so freshness cannot drift between components.
    """

    return (
        "{ git rev-parse HEAD; "
        "git -c core.fileMode=false diff --no-ext-diff --binary HEAD -- .; "
        "git ls-files --others --exclude-standard -z; "
        "git ls-files --others --exclude-standard -z | "
        "xargs -0 -r git hash-object; } | git hash-object --stdin"
    )


def fallback_artifact_fingerprint(
    changed_files: List[str],
    diff_stat: str,
    diff_check: str,
) -> str:
    """Stable fallback for limited executors used outside a full git runtime."""

    payload = "\n".join((*changed_files, diff_stat, diff_check))
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def normalize_repo_path(path: str) -> str:
    """Return a stable repository-relative path representation."""
    normalized = str(path or "").strip().strip("'\"").replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def is_disallowed_patch_path(path: str) -> bool:
    """Reject generated, compiled, editor, and patch-conflict artifacts.

    This intentionally does not reject ordinary binary assets such as images or
    PDFs: they may be legitimate deliverables in non-SWE workloads.
    """
    normalized = normalize_repo_path(path)
    if not normalized:
        return False
    parts = normalized.split("/")
    lowered = [part.lower() for part in parts]
    return bool(
        any(part in _GENERATED_OR_TRANSIENT_DIRS for part in lowered)
        or lowered[-1] in _GENERATED_OR_TRANSIENT_NAMES
        or lowered[-1].endswith(_GENERATED_OR_TRANSIENT_SUFFIXES)
        or lowered[-1].endswith("~")
    )


def is_source_like_path(path: str) -> bool:
    """Return whether a path is a non-test deliverable change.

    The legacy name is retained for callers, but the policy deliberately allows
    documentation and product assets so the guard is useful outside code-only
    benchmarks.
    """
    normalized = normalize_repo_path(path)
    if not normalized:
        return False
    parts = [part.lower() for part in normalized.split("/")]
    if is_disallowed_patch_path(normalized):
        return False
    if parts[0] in {"tmp", "temp"} or is_test_path(normalized):
        return False
    return True


def submission_block_reason(
    patch: Dict[str, Any],
    *,
    require_nonempty: bool = True,
    require_valid: bool = True,
) -> Tuple[str, str]:
    """Return a stable error code and operator-facing reason for a blocked patch."""
    state = str(patch.get("patch_state") or "unknown")
    if require_nonempty and state == "none":
        return (
            "empty_source_patch",
            "submission requires a non-test deliverable patch",
        )
    if require_valid and state == "unknown":
        return (
            "patch_inspection_failed",
            str(patch.get("inspection_error") or "repository patch state is unknown"),
        )
    if require_valid and not bool(patch.get("patch_valid", True)):
        issues = patch.get("validation_issues") or ["repository patch validation failed"]
        return "invalid_patch", "; ".join(str(issue) for issue in issues[:6])
    return "", ""


async def inspect_repo_patch(env: Any) -> Dict[str, Any]:
    """Return tracked/untracked patch state and deterministic hygiene checks."""
    executor = getattr(env, "_executor", None)
    if executor is None or not hasattr(executor, "execute_command"):
        return {
            "patch_state": "unknown",
            "changed_files": [],
            "all_changed_files": [],
            "invalid_files": [],
            "diff_stat": "",
            "patch_valid": False,
            "validation_issues": ["repository executor unavailable"],
            "inspection_error": "repository executor unavailable",
        }
    repo_path = str(getattr(executor, "repo_path", "") or "").strip()
    if not repo_path.startswith("/"):
        return {
            "patch_state": "unknown",
            "changed_files": [],
            "all_changed_files": [],
            "invalid_files": [],
            "diff_stat": "",
            "patch_valid": False,
            "validation_issues": ["repository path unavailable"],
            "inspection_error": "repository path unavailable",
        }

    quoted = shlex.quote(repo_path)
    files_command = (
        f"cd {quoted} && "
        "{ git -c core.fileMode=false diff --name-only HEAD -- .; "
        "git ls-files --others --exclude-standard; }"
    )
    stat_command = (
        f"cd {quoted} && "
        "git -c core.fileMode=false diff --no-ext-diff --stat HEAD -- ."
    )
    diff_check_command = (
        f"cd {quoted} && "
        "git -c core.fileMode=false diff --check HEAD -- ."
    )
    fingerprint_command = (
        f"cd {quoted} && {repository_state_fingerprint_pipeline()}"
    )
    try:
        try:
            files_output, files_code = await executor.execute_command(
                files_command, timeout=20
            )
            stat_output, stat_code = await executor.execute_command(
                stat_command, timeout=20
            )
            diff_check_output, diff_check_code = await executor.execute_command(
                diff_check_command, timeout=20
            )
            fingerprint_output, fingerprint_code = await executor.execute_command(
                fingerprint_command, timeout=20
            )
        except TypeError:
            files_output, files_code = await executor.execute_command(files_command)
            stat_output, stat_code = await executor.execute_command(stat_command)
            diff_check_output, diff_check_code = await executor.execute_command(
                diff_check_command
            )
            fingerprint_output, fingerprint_code = await executor.execute_command(
                fingerprint_command
            )
    except Exception as exc:
        return {
            "patch_state": "unknown",
            "changed_files": [],
            "all_changed_files": [],
            "invalid_files": [],
            "diff_stat": "",
            "patch_valid": False,
            "validation_issues": [str(exc)],
            "inspection_error": str(exc),
        }

    if files_code not in (0, None):
        return {
            "patch_state": "unknown",
            "changed_files": [],
            "all_changed_files": [],
            "invalid_files": [],
            "diff_stat": "",
            "patch_valid": False,
            "validation_issues": [f"git status command failed with code {files_code}"],
            "inspection_error": f"git status command failed with code {files_code}",
        }
    all_changed_files: List[str] = list(
        dict.fromkeys(
            normalize_repo_path(line)
            for line in str(files_output or "").splitlines()
            if normalize_repo_path(line)
        )
    )
    changed_files: List[str] = list(
        dict.fromkeys(
            path for path in all_changed_files if is_source_like_path(path)
        )
    )
    invalid_files = [
        path for path in all_changed_files if is_disallowed_patch_path(path)
    ]
    validation_issues: List[str] = []
    if invalid_files:
        validation_issues.append(
            "generated/transient files present: " + ", ".join(invalid_files[:8])
        )
    if diff_check_code not in (0, None):
        detail = " ".join(str(diff_check_output or "").split())[:800]
        validation_issues.append(
            "git diff --check failed" + (f": {detail}" if detail else "")
        )
    raw_fingerprint = str(fingerprint_output or "").strip()
    artifact_fingerprint = (
        raw_fingerprint
        if fingerprint_code in (0, None)
        and len(raw_fingerprint) in {40, 64}
        and all(char in "0123456789abcdefABCDEF" for char in raw_fingerprint)
        else fallback_artifact_fingerprint(
            all_changed_files,
            str(stat_output or "").strip(),
            str(diff_check_output or "").strip(),
        )
    )
    return {
        "patch_state": "nonempty" if changed_files else "none",
        "changed_files": changed_files,
        "all_changed_files": all_changed_files,
        "invalid_files": invalid_files,
        "diff_stat": str(stat_output or "").strip() if stat_code in (0, None) else "",
        "diff_check": str(diff_check_output or "").strip(),
        "patch_valid": not validation_issues,
        "validation_issues": validation_issues,
        "inspection_error": "",
        "repo_revision": artifact_fingerprint,
        "artifact_fingerprint": artifact_fingerprint,
    }


def _checkpoint_key(branch_id: str, artifact_fingerprint: str) -> str:
    return hashlib.sha256(
        f"{branch_id}\0{artifact_fingerprint}".encode("utf-8", errors="replace")
    ).hexdigest()[:24]


async def capture_repo_checkpoint(
    env: Any,
    *,
    branch_id: str,
    artifact_fingerprint: str,
) -> Dict[str, Any]:
    """Capture a restorable repository artifact without changing the worktree.

    The snapshot lives below ``.git`` so ordinary clean/reset operations cannot
    remove it. It stores changed and untracked deliverable files plus explicit
    deletions, and is therefore independent of language or benchmark.
    """

    executor = getattr(env, "_executor", None)
    repo_path = str(getattr(executor, "repo_path", "") or "").strip()
    artifact = str(artifact_fingerprint or "").strip()
    if (
        executor is None
        or not hasattr(executor, "execute_command")
        or not repo_path.startswith("/")
        or not artifact
    ):
        return {"captured": False, "error": "repository checkpoint unavailable"}

    key = _checkpoint_key(str(branch_id), artifact)
    quoted_repo = shlex.quote(repo_path)
    quoted_artifact = shlex.quote(artifact)
    command = (
        f"cd {quoted_repo} && set -e && "
        f"checkpoint_dir=.git/gatetree-checkpoints/{key} && "
        "rm -rf -- \"$checkpoint_dir\" && mkdir -p -- \"$checkpoint_dir\" && "
        "git diff --no-renames --name-only --diff-filter=D -z HEAD -- . > "
        "\"$checkpoint_dir/deleted.zlist\" && "
        "{ git diff --no-renames --name-only --diff-filter=ACMRTUXB -z HEAD -- .; "
        "git ls-files --others --exclude-standard -z; } > \"$checkpoint_dir/files.zlist\" && "
        "if [ -s \"$checkpoint_dir/files.zlist\" ]; then "
        "tar --null -T \"$checkpoint_dir/files.zlist\" -cf \"$checkpoint_dir/artifact.tar\"; "
        "else tar -cf \"$checkpoint_dir/artifact.tar\" --files-from /dev/null; fi && "
        f"printf %s {quoted_artifact} > \"$checkpoint_dir/fingerprint\""
    )
    try:
        output, code = await executor.execute_command(command, timeout=60)
    except TypeError:
        output, code = await executor.execute_command(command)
    except Exception as exc:
        return {"captured": False, "error": str(exc)}
    if code not in (0, None):
        return {
            "captured": False,
            "error": f"checkpoint capture failed with code {code}: {str(output)[:400]}",
        }
    return {
        "captured": True,
        "checkpoint_id": key,
        "artifact_fingerprint": artifact,
    }


async def restore_repo_checkpoint(
    env: Any,
    *,
    branch_id: str,
    artifact_fingerprint: str,
) -> Dict[str, Any]:
    """Restore a previously captured artifact and verify its exact identity."""

    executor = getattr(env, "_executor", None)
    repo_path = str(getattr(executor, "repo_path", "") or "").strip()
    artifact = str(artifact_fingerprint or "").strip()
    if (
        executor is None
        or not hasattr(executor, "execute_command")
        or not repo_path.startswith("/")
        or not artifact
    ):
        return {"restored": False, "error": "repository checkpoint unavailable"}

    key = _checkpoint_key(str(branch_id), artifact)
    quoted_repo = shlex.quote(repo_path)
    quoted_artifact = shlex.quote(artifact)
    command = (
        f"cd {quoted_repo} && set -e && "
        f"checkpoint_dir=.git/gatetree-checkpoints/{key} && "
        "test -f \"$checkpoint_dir/artifact.tar\" && "
        f"test \"$(cat \"$checkpoint_dir/fingerprint\")\" = {quoted_artifact} && "
        "git reset --hard HEAD >/dev/null && git clean -fd >/dev/null && "
        "tar -xf \"$checkpoint_dir/artifact.tar\" && "
        "if [ -s \"$checkpoint_dir/deleted.zlist\" ]; then "
        "xargs -0 -r rm -rf -- < \"$checkpoint_dir/deleted.zlist\"; fi && "
        f"test \"$({repository_state_fingerprint_pipeline()})\" = {quoted_artifact}"
    )
    try:
        output, code = await executor.execute_command(command, timeout=60)
    except TypeError:
        output, code = await executor.execute_command(command)
    except Exception as exc:
        return {"restored": False, "error": str(exc)}
    if code not in (0, None):
        return {
            "restored": False,
            "error": f"checkpoint restore failed with code {code}: {str(output)[:400]}",
        }
    return {
        "restored": True,
        "checkpoint_id": key,
        "artifact_fingerprint": artifact,
    }
