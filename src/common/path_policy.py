"""Repository-path policy shared by SWE-bench runtime guards."""

from __future__ import annotations

import re


_TEST_DIRECTORIES = {
    "__snapshots__",
    "__tests__",
    "spec",
    "specs",
    "test",
    "testdata",
    "testing",
    "tests",
}
_GENERATED_DIRECTORIES = {
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
}
_TEST_FILE_RE = re.compile(
    r"(?:"
    r"^conftest\.py$|"
    r"^test_.+\.[^.]+$|"
    r".+_(?:test|spec)\.[^.]+$|"
    r".+\.(?:test|spec)\.[^.]+$"
    r")",
    re.IGNORECASE,
)


def _parts(path: str) -> tuple[str, ...]:
    normalized = str(path or "").strip().strip("'\"").replace("\\", "/")
    return tuple(part.lower() for part in normalized.split("/") if part not in {"", "."})


def is_test_path(path: str) -> bool:
    """Return whether *path* is test code/data across common repository layouts."""

    parts = _parts(path)
    if not parts:
        return False
    return any(part in _TEST_DIRECTORIES for part in parts) or bool(
        _TEST_FILE_RE.fullmatch(parts[-1])
    )


def is_generated_test_artifact(path: str) -> bool:
    """Return whether *path* is disposable output created while tests run."""

    parts = _parts(path)
    if not parts:
        return False
    return any(part in _GENERATED_DIRECTORIES for part in parts) or parts[-1].endswith(
        (".pyc", ".pyo")
    )
