"""Test-suite runners and build-system detection."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import Execution, RunResult, SetupError
from .jvm_runner import GradleRunner, MavenRunner
from .pytest_runner import PytestRunner


def detect_build(repo: Path) -> Optional[str]:
    """Return "pytest", "maven", "gradle" or None for the repository root."""
    repo = Path(repo)
    if (repo / "pom.xml").exists():
        return "maven"
    if any((repo / f).exists() for f in ("build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts")):
        return "gradle"
    if any((repo / f).exists() for f in ("pytest.ini", "setup.py", "setup.cfg", "pyproject.toml", "tox.ini",
                                         "requirements.txt", "conftest.py")):
        return "pytest"
    if list(repo.glob("test*/**/test_*.py"))[:1] or list(repo.glob("test_*.py"))[:1]:
        return "pytest"
    return None


def language_of(build: Optional[str]) -> Optional[str]:
    return {"pytest": "python", "maven": "java", "gradle": "java"}.get(build or "")


__all__ = ["Execution", "RunResult", "SetupError", "PytestRunner", "MavenRunner", "GradleRunner",
           "detect_build", "language_of"]
