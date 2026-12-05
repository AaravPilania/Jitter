"""Run a Python project's pytest suite repeatedly with controlled order."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence

from .base import FAILED, PASSED, SKIPPED, Execution, RunResult, SetupError

PLUGIN_DIR = Path(__file__).resolve().parent

REQ_CANDIDATES = [
    "requirements-dev.txt", "requirements_dev.txt", "requirements-test.txt", "requirements_test.txt",
    "test-requirements.txt", "test_requirements.txt", "dev-requirements.txt", "requirements/test.txt",
    "requirements/dev.txt", "requirements/testing.txt", "tests/requirements.txt", "requirements.txt",
]


def _collapse(rec: dict) -> str:
    phases = [rec.get("setup"), rec.get("call"), rec.get("teardown")]
    if any(p == "failed" for p in phases):
        return FAILED
    if rec.get("setup") == "skipped" or rec.get("call") == "skipped":
        return SKIPPED
    return PASSED


class PytestRunner:
    kind = "pytest"
    supports_repeat = True

    def __init__(self, repo: Path, python: Optional[str] = None, setup_cmd: Optional[str] = None,
                 timeout: int = 1800, log=print, pytest_args: Sequence[str] = (), use_current_env: bool = False):
        self.repo = Path(repo)
        self.workdir = self.repo / ".jitter"
        self.venv = self.workdir / "venv"
        self.base_python = python or sys.executable
        self.setup_cmd = setup_cmd
        self.timeout = timeout
        self.log = log
        self.pytest_args = list(pytest_args)
        self.setup_log = self.workdir / "setup.log"
        self.use_current_env = use_current_env

    @property
    def python(self) -> str:
        if self.use_current_env:
            return self.base_python
        return str(self.venv / "bin" / "python")

    def _sh(self, args, timeout=1800, env=None, log_to=None):
        r = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=timeout, env=env)
        if log_to is not None:
            with open(log_to, "a") as fh:
                fh.write(f"$ {' '.join(map(str, args))}\n{r.stdout[-4000:]}\n{r.stderr[-4000:]}\n")
        return r

    def setup(self) -> str:
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / ".gitignore").write_text("*\n")
        if self.use_current_env:
            if self._sh([self.python, "-c", "import pytest"]).returncode != 0:
                raise SetupError("pytest is not importable in the current environment")
            return f"using current interpreter {self.python}"
        if not Path(self.python).exists():
            r = self._sh([self.base_python, "-m", "venv", str(self.venv)], log_to=self.setup_log)
            if r.returncode != 0:
                raise SetupError(f"could not create venv: {r.stderr[-300:]}")
        pip = [self.python, "-m", "pip", "install", "-q", "--disable-pip-version-check"]
        self._sh(pip + ["-U", "pip", "setuptools", "wheel"], log_to=self.setup_log)
        steps = []
        if self.setup_cmd:
            r = subprocess.run(self.setup_cmd, shell=True, cwd=self.repo, capture_output=True, text=True,
                               env={**os.environ, "VIRTUAL_ENV": str(self.venv),
                                    "PATH": f"{self.venv / 'bin'}:{os.environ['PATH']}"})
            steps.append(f"custom setup rc={r.returncode}")
        else:
            for req in REQ_CANDIDATES:
                if (self.repo / req).exists():
                    r = self._sh(pip + ["-r", req], log_to=self.setup_log)
                    steps.append(f"{req} rc={r.returncode}")
            if any((self.repo / f).exists() for f in ("setup.py", "pyproject.toml", "setup.cfg")):
                ok = False
                for extra in ("[test]", "[tests]", "[testing]", "[dev]", ""):
                    r = self._sh(pip + ["-e", f".{extra}"], log_to=self.setup_log)
                    if r.returncode == 0:
                        steps.append(f"pip install -e .{extra} ok")
                        ok = True
                        break
                if not ok:
                    steps.append("pip install -e . failed")
        if self._sh([self.python, "-c", "import pytest"]).returncode != 0:
            self._sh(pip + ["pytest"], log_to=self.setup_log)
            steps.append("installed pytest")
        if self._sh([self.python, "-c", "import pytest"]).returncode != 0:
            raise SetupError("pytest is not importable in the project environment")
        return "; ".join(steps)

    def _invoke(self, label: str, order: str, seed: Optional[int], select: Optional[List[str]] = None,
                duplicate: bool = False, stress: str = "none") -> RunResult:
        with tempfile.TemporaryDirectory() as td:
            report = Path(td) / "report.json"
            env = {**os.environ, "JITTER_REPORT": str(report),
                   "JITTER_SEED": "none" if seed is None else str(seed),
                   "PYTHONPATH": f"{PLUGIN_DIR}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
                   "PYTHONDONTWRITEBYTECODE": "1"}
            if duplicate:
                env["JITTER_DUPLICATE"] = "1"
            args = [self.python, "-m", "pytest", "-p", "jitter_pytest_plugin", "-p", "no:randomly",
                    "-p", "no:random_order", "-p", "no:cacheprovider", "-q",
                    "--rootdir", str(self.repo), *self.pytest_args]
            if select:
                sel = Path(td) / "select.txt"
                sel.write_text("\n".join(select))
                env["JITTER_SELECT_FILE"] = str(sel)
                files = sorted({s.split("::")[0] for s in select})
                args += files
            t0 = time.time()
            try:
                r = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=self.timeout, env=env)
                rc, note = r.returncode, ""
                tail = (r.stdout or "")[-1500:] + (r.stderr or "")[-1500:]
            except subprocess.TimeoutExpired:
                rc, note, tail = -1, f"timed out after {self.timeout}s", ""
            wall = time.time() - t0
            execs: List[Execution] = []
            if report.exists():
                data = json.loads(report.read_text())
                execs = [Execution(rec["id"], _collapse(rec), rec.get("duration", 0.0)) for rec in data["executions"]]
            elif not note:
                note = "no report produced: " + tail.strip().splitlines()[-1] if tail.strip() else "no report produced"
        return RunResult(label, order, stress, seed, execs, wall, rc, note)

    def run_suite(self, label: str, seed: Optional[int], stress: str = "none") -> RunResult:
        return self._invoke(label, "original" if seed is None else "shuffled", seed, stress=stress)

    def run_selected(self, label: str, test_ids: List[str], stress: str = "none") -> RunResult:
        return self._invoke(label, "fixed-subset", None, select=test_ids, stress=stress)

    def run_repeat_in_session(self, label: str, test_ids: List[str]) -> RunResult:
        return self._invoke(label, "repeat-in-session", None, select=test_ids, duplicate=True)
