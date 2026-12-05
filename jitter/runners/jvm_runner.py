"""Run Maven / Gradle test suites repeatedly with randomised class & method order."""
from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .base import Execution, RunResult, SetupError, normalise_java_id, parse_junit_xml

MAVEN_SKIPS = [
    "-Drat.skip=true", "-Dcheckstyle.skip=true", "-Denforcer.skip=true", "-Dspotbugs.skip=true",
    "-Dfindbugs.skip=true", "-Djacoco.skip=true", "-Dlicense.skip=true", "-Danimal.sniffer.skip=true",
    "-Dmaven.javadoc.skip=true", "-Dpmd.skip=true", "-Dspotless.check.skip=true", "-Dspotless.apply.skip=true",
    "-Dgpg.skip=true", "-Dmdep.analyze.skip=true", "-Dbasepom.check.skip-all=true", "-Dsortpom.skip=true",
    "-Dformatter.skip=true", "-Dimpsort.skip=true", "-Djapicmp.skip=true", "-Drevapi.skip=true",
]
# Pinned so runOrder.random.seed and Class#m1+m2 selection exist even when the project pins an old surefire;
# the project's own surefire <configuration> still applies.
SUREFIRE = "org.apache.maven.plugins:maven-surefire-plugin:3.2.5:test"
JUNIT5_RANDOM = [
    "-Djunit.jupiter.testmethod.order.default=org.junit.jupiter.api.MethodOrderer$Random",
    "-Djunit.jupiter.testclass.order.default=org.junit.jupiter.api.ClassOrderer$Random",
]


RUNNER_SRC = Path(__file__).with_name("JitterJUnit4Runner.java")


def _jdk_tool(name: str) -> str:
    home = os.environ.get("JAVA_HOME")
    if home and (Path(home) / "bin" / name).exists():
        return str(Path(home) / "bin" / name)
    return shutil.which(name) or name


class MavenRunner:
    """Maven projects.

    Engine "junit4" (preferred when the suite is JUnit 4/3): every run goes through
    JitterJUnit4Runner, which executes an exact class-grouped method order in one JVM, so method
    order inside a class is shuffled too and in-session re-execution is possible. Engine
    "surefire": falls back to surefire's runOrder=random, which only shuffles classes for JUnit 4
    (JUnit 5 methods are shuffled via MethodOrderer$Random).
    """
    kind = "maven"

    def __init__(self, repo: Path, module: Optional[str] = None, timeout: int = 3600, log=print,
                 extra_args: Optional[List[str]] = None, engine: str = "auto"):
        self.repo = Path(repo)
        self.module = module
        self.timeout = timeout
        self.log = log
        self.extra = list(extra_args or [])
        self.workdir = self.repo / ".jitter"
        self.setup_log = self.workdir / "setup.log"
        self.mvn = shutil.which("mvn") or "mvn"
        self.engine_pref = engine
        self.engine = "surefire"
        self.engine_note = ""
        self.classes: "OrderedDict[str, List[str]]" = OrderedDict()
        self.pair_of: Dict[str, Tuple[str, str]] = {}
        self.classpath = ""

    @property
    def supports_repeat(self) -> bool:
        return self.engine == "junit4"

    def _base(self) -> List[str]:
        args = [self.mvn, "-B", "-e", *MAVEN_SKIPS, *self.extra]
        if self.module:
            args += ["-pl", self.module]
        return args

    def _reports_root(self) -> Path:
        return self.repo / self.module if self.module else self.repo

    def setup(self) -> str:
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / ".gitignore").write_text("*\n")
        args = [self.mvn, "-B", "-e", *MAVEN_SKIPS, *self.extra, "-DskipTests", "install"]
        if self.module:
            args += ["-pl", self.module, "-am"]
        t0 = time.time()
        r = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=self.timeout)
        self.setup_log.write_text(r.stdout[-20000:] + r.stderr[-5000:])
        if r.returncode != 0:
            raise SetupError("mvn install -DskipTests failed (see .jitter/setup.log)")
        summary = f"mvn install -DskipTests ok in {time.time() - t0:.0f}s"
        if self.engine_pref != "surefire":
            try:
                summary += "; " + self._setup_junit4()
            except SetupError as e:
                self.engine_note = str(e)
                summary += f"; method-level ordering unavailable ({e}); using surefire runOrder=random"
        return summary

    def _setup_junit4(self) -> str:
        root = self._reports_root()
        cpfile = (self.workdir / "classpath.txt").resolve()
        args = [self.mvn, "-B", "-q", *self.extra, "dependency:build-classpath", "-Dmdep.includeScope=test",
                f"-Dmdep.outputFile={cpfile}"]
        if self.module:
            args += ["-pl", self.module]
        r = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=self.timeout)
        if r.returncode != 0 or not cpfile.exists():
            raise SetupError("could not resolve the test classpath")
        deps = cpfile.read_text().strip()
        if not re.search(r"[/\\]junit[/\\]junit[/\\]|junit-4\.", deps):
            raise SetupError("JUnit 4 is not on the test classpath")
        if "junit-jupiter-engine" in deps:
            raise SetupError("suite uses the JUnit 5 engine")
        self.classpath = os.pathsep.join([str(root / "target" / "test-classes"), str(root / "target" / "classes"), deps])
        out = self.workdir / "runner"
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([_jdk_tool("javac"), "-nowarn", "-cp", self.classpath, "-d", str(out), str(RUNNER_SRC)],
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise SetupError("could not compile JitterJUnit4Runner: " + r.stderr[-300:])
        listing = self._invoke("discovery", "original", None)
        for e in listing.executions:
            cls, _, meth = e.test_id.rpartition(".")
            if e.test_id not in self.pair_of:
                self.pair_of[e.test_id] = (cls, meth)
                self.classes.setdefault(cls, []).append(meth)
        if not self.pair_of:
            raise SetupError("surefire listed no tests")
        self.engine = "junit4"
        return (f"JUnit 4 method-level ordering via JitterJUnit4Runner "
                f"({len(self.pair_of)} tests in {len(self.classes)} classes, listed by one surefire run)")

    def _ordered_pairs(self, seed) -> List[Tuple[str, str]]:
        items = [(c, list(ms)) for c, ms in self.classes.items()]
        if seed == "reverse":
            items = [(c, ms[::-1]) for c, ms in items[::-1]]
        elif seed is not None:
            rng = random.Random(int(seed))
            rng.shuffle(items)
            for _, ms in items:
                rng.shuffle(ms)
        return [(c, m) for c, ms in items for m in ms]

    def _run_junit4(self, label: str, order: str, seed, pairs: List[Tuple[str, str]], stress: str) -> RunResult:
        root = self._reports_root()
        listfile, outfile = self.workdir / "order.txt", self.workdir / "results.tsv"
        listfile.write_text("".join(f"{c}#{m}\n" for c, m in pairs))
        if outfile.exists():
            outfile.unlink()
        cmd = [_jdk_tool("java"), "-Djava.awt.headless=true", f"-Dbasedir={root}",
               "-cp", str((self.workdir / "runner").resolve()) + os.pathsep + self.classpath,
               "JitterJUnit4Runner", str(listfile.resolve()), str(outfile.resolve())]
        t0 = time.time()
        note = ""
        try:
            r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=self.timeout)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc, note = -1, f"timed out after {self.timeout}s"
        execs = []
        if outfile.exists():
            for line in outfile.read_text(errors="replace").splitlines():
                parts = line.split("\t")
                if len(parts) == 4:
                    try:
                        dur = float(parts[3])
                    except ValueError:
                        dur = 0.0
                    execs.append(Execution(normalise_java_id(parts[0], parts[1]), parts[2], dur))
        return RunResult(label, order, stress, seed, execs, time.time() - t0, rc, note)

    def _clear_reports(self):
        for d in self._reports_root().rglob("surefire-reports"):
            if d.is_dir() and ".jitter" not in d.parts:
                shutil.rmtree(d, ignore_errors=True)

    def _invoke(self, label: str, order: str, seed: Optional[int], select: Optional[List[str]] = None,
                stress: str = "none") -> RunResult:
        self._clear_reports()
        args = self._base() + ["-Dmaven.test.failure.ignore=true", "-DfailIfNoTests=false",
                               "-Dsurefire.failIfNoSpecifiedTests=false", "-DtrimStackTrace=true",
                               "-Dsurefire.rerunFailingTestsCount=0"]
        if seed == "reverse":
            args += ["-Dsurefire.runOrder=reversealphabetical"]
        elif seed is not None:
            args += ["-Dsurefire.runOrder=random", f"-Dsurefire.runOrder.random.seed={seed}",
                     *JUNIT5_RANDOM, f"-Djunit.jupiter.execution.order.random.seed={seed}"]
        else:
            args += ["-Dsurefire.runOrder=alphabetical"]
        if select:
            by_class = defaultdict(list)
            for tid in select:
                cls, _, meth = tid.rpartition(".")
                by_class[cls].append(meth)
            args.append("-Dtest=" + ",".join(f"{c}#{'+'.join(ms)}" for c, ms in by_class.items()))
        args.append(SUREFIRE)
        t0 = time.time()
        try:
            r = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=self.timeout)
            rc, note = r.returncode, "" if r.returncode == 0 else (r.stdout or "")[-600:]
        except subprocess.TimeoutExpired:
            rc, note = -1, f"timed out after {self.timeout}s"
        wall = time.time() - t0
        execs = parse_junit_xml(sorted(self._reports_root().rglob("surefire-reports/TEST-*.xml")))
        return RunResult(label, order, stress, seed, execs, wall, rc, note if not execs else "")

    def run_suite(self, label: str, seed: Optional[int], stress: str = "none") -> RunResult:
        order = "original" if seed is None else "shuffled"
        if self.engine == "junit4":
            return self._run_junit4(label, order, seed, self._ordered_pairs(seed), stress)
        return self._invoke(label, order, seed, stress=stress)

    def run_selected(self, label: str, test_ids: List[str], stress: str = "none") -> RunResult:
        if self.engine == "junit4":
            pairs = [self.pair_of[t] for t in test_ids if t in self.pair_of]
            return self._run_junit4(label, "fixed-subset", None, pairs, stress)
        return self._invoke(label, "fixed-subset", None, select=test_ids, stress=stress)

    def run_repeat_in_session(self, label: str, test_ids: List[str]) -> RunResult:
        pairs = [self.pair_of[t] for t in test_ids if t in self.pair_of]
        return self._run_junit4(label, "repeat-in-session", None, [p for p in pairs for _ in (0, 1)], "none")


GRADLE_INIT = """
allprojects {
    tasks.withType(Test).configureEach {
        ignoreFailures = true
        outputs.upToDateWhen { false }
        def seed = System.getenv('JITTER_SEED')
        if (seed != null && seed != 'none') {
            systemProperty 'junit.jupiter.testmethod.order.default', 'org.junit.jupiter.api.MethodOrderer$Random'
            systemProperty 'junit.jupiter.testclass.order.default', 'org.junit.jupiter.api.ClassOrderer$Random'
            systemProperty 'junit.jupiter.execution.order.random.seed', seed
        }
    }
}
"""


class GradleRunner:
    kind = "gradle"

    def __init__(self, repo: Path, timeout: int = 3600, log=print, task: str = "test"):
        self.repo = Path(repo)
        self.timeout = timeout
        self.log = log
        self.task = task
        self.workdir = self.repo / ".jitter"
        wrapper = self.repo / "gradlew"
        self.gradle = [str(wrapper)] if wrapper.exists() else [shutil.which("gradle") or "gradle"]

    def setup(self) -> str:
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / ".gitignore").write_text("*\n")
        (self.workdir / "init.gradle").write_text(GRADLE_INIT)
        r = subprocess.run(self.gradle + ["--no-daemon", "-q", "testClasses"], cwd=self.repo,
                           capture_output=True, text=True, timeout=self.timeout)
        (self.workdir / "setup.log").write_text(r.stdout[-20000:] + r.stderr[-5000:])
        if r.returncode != 0:
            raise SetupError("gradle testClasses failed (see .jitter/setup.log)")
        return "gradle testClasses ok"

    def _invoke(self, label, order, seed, select=None, stress="none") -> RunResult:
        for d in self.repo.rglob("build/test-results"):
            shutil.rmtree(d, ignore_errors=True)
        args = self.gradle + ["--no-daemon", "-q", "--continue", "-I", str(self.workdir / "init.gradle"), self.task]
        for tid in select or []:
            args += ["--tests", tid]
        env = {**os.environ, "JITTER_SEED": "none" if seed is None else ("0" if seed == "reverse" else str(seed))}
        t0 = time.time()
        try:
            r = subprocess.run(args, cwd=self.repo, capture_output=True, text=True, timeout=self.timeout, env=env)
            rc, note = r.returncode, ""
        except subprocess.TimeoutExpired:
            rc, note = -1, f"timed out after {self.timeout}s"
        execs = parse_junit_xml(sorted(self.repo.rglob("build/test-results/**/TEST-*.xml")))
        return RunResult(label, order, stress, seed, execs, time.time() - t0, rc, note)

    def run_suite(self, label, seed, stress="none") -> RunResult:
        return self._invoke(label, "original" if seed is None else "shuffled", seed, stress=stress)

    def run_selected(self, label, test_ids, stress="none") -> RunResult:
        return self._invoke(label, "fixed-subset", None, select=test_ids, stress=stress)
