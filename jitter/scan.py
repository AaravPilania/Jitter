"""End-to-end scan: static ranking -> randomized reruns -> targeted reruns -> classification."""
from __future__ import annotations

import json
import os
import platform
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import __version__
from .classify import classify, collect_evidence
from .model import RiskModel
from .repo import resolve
from .runners import GradleRunner, MavenRunner, PytestRunner, RunResult, SetupError, detect_build, language_of
from .runners.base import FAILED, PASSED
from .static.discovery import discover_tests
from .static.features import static_causes
from .stress import cpu_stress, net_delay, net_delay_available


@dataclass
class ScanConfig:
    target: str
    rev: Optional[str] = None
    runs: int = 5                     # shuffled full-suite runs
    rerun_top: int = 25               # top-risk tests given targeted reruns
    reruns: int = 5                   # targeted reruns per perturbation
    stress: Sequence[str] = ("cpu",)  # extra perturbations for targeted reruns: cpu, net
    repeat_in_session: bool = True    # python: run targets twice per session (non-idempotency)
    static_only: bool = False
    budget_minutes: Optional[float] = None
    module: Optional[str] = None      # maven module (-pl)
    setup_cmd: Optional[str] = None
    python: Optional[str] = None
    use_current_env: bool = False
    pytest_args: Sequence[str] = ()
    known: Optional[str] = None       # "idoft" or path to newline-separated test ids
    model_path: Optional[str] = None
    timeout: int = 1800
    seed_base: int = 1


@dataclass
class Clock:
    budget_s: Optional[float]
    t0: float = field(default_factory=time.time)

    def exhausted(self) -> bool:
        return self.budget_s is not None and time.time() - self.t0 > self.budget_s


def base_id(test_id: str) -> str:
    return re.sub(r"\[.*\]$", "", test_id)


def load_known(cfg: ScanConfig, meta: dict, language: Optional[str]) -> Dict[str, str]:
    if not cfg.known:
        return {}
    if cfg.known != "idoft":
        lines = Path(cfg.known).read_text().split("\n")
        return {base_id(l.strip()): "known" for l in lines if l.strip()}
    import pandas as pd
    raw = Path(__file__).resolve().parent.parent / "data" / "raw"
    url = (meta.get("url") or "").rstrip("/").lower()
    out: Dict[str, str] = {}
    for fname, col in (("idoft_py_data.csv", "Pytest Test Name (PathToFile::TestClass::TestMethod or PathToFile::TestMethod)"),
                       ("idoft_pr_data.csv", "Fully-Qualified Test Name (packageName.ClassName.methodName)")):
        p = raw / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df = df[df["Project URL"].str.rstrip("/").str.lower() == url]
        at_sha = df[df["SHA Detected"].str.strip() == meta.get("sha", "")]
        df = at_sha if len(at_sha) else df
        for _, row in df.iterrows():
            out[base_id(str(row[col]).strip())] = str(row["Category"])
    return out


def expected_random_cost(durations: np.ndarray, is_flaky: np.ndarray, frac: float) -> float:
    """Expected cumulative duration to reach ceil(frac*F) of F flaky tests under a uniformly random order."""
    F = int(is_flaky.sum())
    if F == 0:
        return float("nan")
    k = int(np.ceil(frac * F))
    non = durations[~is_flaky].sum()
    mean_flaky = durations[is_flaky].mean()
    return float(non * k / (F + 1) + k * mean_flaky)


def ranked_cost(durations: np.ndarray, is_flaky: np.ndarray, order: np.ndarray, frac: float) -> tuple:
    F = int(is_flaky.sum())
    k = int(np.ceil(frac * F))
    cum_t, found = 0.0, 0
    for n, i in enumerate(order, 1):
        cum_t += durations[i]
        found += int(is_flaky[i])
        if found >= k:
            return n, cum_t
    return len(order), cum_t


def scan(cfg: ScanConfig, log: Callable[[str], None] = print) -> dict:
    t_start = time.time()
    clock = Clock(cfg.budget_minutes * 60 if cfg.budget_minutes else None)
    repo, meta = resolve(cfg.target, cfg.rev)
    build = detect_build(repo)
    language = language_of(build)
    log(f"[jitter] repo={meta.get('url', repo)} sha={meta.get('sha', '?')[:12]} build={build or 'unknown'}")

    tests = discover_tests(repo, language)
    model = RiskModel.load(Path(cfg.model_path) if cfg.model_path else None)
    scores = model.score(tests)
    order = np.argsort(-scores, kind="mergesort")
    ranked = [tests[i] for i in order]
    risk = {t.test_id: float(scores[i]) for i, t in enumerate(tests)}
    signals = {t.test_id: static_causes(t) for t in tests}
    rank_of = {t.test_id: r for r, t in enumerate(ranked, 1)}
    log(f"[jitter] discovered {len(tests)} tests statically; ranked with {model.name}")

    report: dict = {
        "jitter_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repo": {"url": meta.get("url"), "sha": meta.get("sha"), "build": build, "language": language},
        "host": {"platform": platform.platform(), "cpus": os.cpu_count(), "python": platform.python_version()},
        "config": {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in cfg.__dict__.items()},
        "model": model.name,
        "n_tests_static": len(tests),
        "mode": "active",
        "runs": [],
    }
    known = load_known(cfg, meta, language)
    if known:
        report["known_flaky"] = {"source": cfg.known, "n": len(known)}

    def static_rows(limit=None):
        return [{"test_id": t.test_id, "file": t.file, "rank": rank_of[t.test_id], "risk": round(risk[t.test_id], 4),
                 "static_signals": signals[t.test_id], "known_flaky": known.get(t.test_id)}
                for t in ranked[:limit]]

    runner = None
    reason = None
    if cfg.static_only:
        reason = "requested with --static-only"
    elif build == "pytest":
        runner = PytestRunner(repo, python=cfg.python, setup_cmd=cfg.setup_cmd, timeout=cfg.timeout,
                              log=log, pytest_args=cfg.pytest_args, use_current_env=cfg.use_current_env)
    elif build == "maven":
        runner = MavenRunner(repo, module=cfg.module, timeout=cfg.timeout, log=log)
    elif build == "gradle":
        runner = GradleRunner(repo, timeout=cfg.timeout, log=log)
    else:
        reason = "no supported build system detected (pytest, Maven, Gradle)"

    runs: List[RunResult] = []
    if runner is not None:
        try:
            t0 = time.time()
            report["setup"] = {"summary": runner.setup(), "seconds": round(time.time() - t0, 1)}
            log(f"[jitter] environment ready in {report['setup']['seconds']}s")
        except SetupError as e:
            reason = f"environment setup failed: {e}"
            runner = None

    if runner is not None:
        first = runner.run_suite("original", None)
        runs.append(first)
        n_pass = sum(e.outcome == PASSED for e in first.executions)
        log(f"[jitter] original order: {len(first.executions)} results, {n_pass} passed, {first.wall_seconds:.1f}s")
        if not first.executions:
            reason = f"test suite produced no results ({first.note or 'rc=' + str(first.returncode)})"
            runner = None

    if runner is None:
        report["mode"] = "static-only"
        report["static_only_reason"] = reason
        report["ranking"] = static_rows()
        report["flaky_tests"] = []
        report["runtime_seconds"] = round(time.time() - t_start, 1)
        log(f"[jitter] STATIC-ONLY mode: {reason}")
        return report

    seeds = (["reverse"] if cfg.runs > 0 else []) + [cfg.seed_base + i for i in range(max(cfg.runs - 1, 0))]
    for seed in seeds:
        if clock.exhausted():
            log("[jitter] time budget reached; skipping remaining shuffled runs")
            break
        r = runner.run_suite("reverse" if seed == "reverse" else f"shuffle-{seed}", seed)
        runs.append(r)
        log(f"[jitter] {'reversed' if seed == 'reverse' else 'shuffled'} run seed={seed}: "
            f"{sum(e.outcome == FAILED for e in r.executions)} failures, {r.wall_seconds:.1f}s")

    suite_ev = collect_evidence(runs, base_id)
    failing_seeds = [s for s in seeds if any(r.seed == s and any(
        e.outcome == FAILED and suite_ev[base_id(e.test_id)].total(PASSED) > 0 for e in r.executions) for r in runs)]
    for seed in failing_seeds:
        if clock.exhausted():
            break
        r = runner.run_suite(f"replay-{seed}", seed)
        r.order = "replay"
        runs.append(r)
        log(f"[jitter] replayed seed={seed}: {sum(e.outcome == FAILED for e in r.executions)} failures")

    executed_ids: Dict[str, str] = {}
    durations: Dict[str, float] = {}
    for e in first.executions:
        executed_ids.setdefault(base_id(e.test_id), e.test_id)
        durations[base_id(e.test_id)] = durations.get(base_id(e.test_id), 0.0) + e.duration
    suspects = [tid for tid, ev in suite_ev.items() if ev.is_flaky]
    top = [t.test_id for t in ranked if t.test_id in executed_ids][: cfg.rerun_top]
    targets = list(dict.fromkeys(top + suspects))
    report["targeted"] = {"top_k": top, "suspects_from_suite_runs": suspects}

    if targets:
        for i in range(cfg.reruns):
            if clock.exhausted():
                break
            r = runner.run_selected(f"targeted-{i + 1}", targets)
            runs.append(r)
        log(f"[jitter] targeted reruns: {len(targets)} tests x {cfg.reruns}")
        for kind in cfg.stress:
            if clock.exhausted():
                break
            if kind == "net" and not net_delay_available():
                report.setdefault("stress_skipped", []).append("net: tc netem unavailable (needs tc, passwordless sudo and the sch_netem kernel module)")
                log("[jitter] skipping net stress: tc netem unavailable on this host")
                continue
            ctx = cpu_stress() if kind == "cpu" else net_delay()
            with ctx as desc:
                for i in range(cfg.reruns):
                    r = runner.run_selected(f"targeted+{kind}-{i + 1}", targets, stress=kind)
                    r.note = desc
                    runs.append(r)
            log(f"[jitter] targeted reruns under {kind} stress ({desc}): {len(targets)} tests x {cfg.reruns}")
        for tid in suspects[:30]:
            r = runner.run_selected(f"isolated-{tid}", [executed_ids.get(tid, tid)])
            runs.append(r)
        if cfg.repeat_in_session and getattr(runner, "supports_repeat", False):
            runs.append(runner.run_repeat_in_session("repeat-in-session", targets))

    evidence = collect_evidence(runs, base_id)
    timeline: Dict[str, List[list]] = {}
    for i, r in enumerate(runs):
        for e in r.executions:
            if e.outcome in (PASSED, FAILED):
                timeline.setdefault(base_id(e.test_id), []).append([i, e.outcome[0]])
    flaky = []
    for tid, ev in evidence.items():
        if not ev.is_flaky:
            continue
        sig = signals.get(tid, [])
        verdict = classify(ev, sig)
        flaky.append({
            "test_id": tid, "rank": rank_of.get(tid), "risk": round(risk.get(tid, float("nan")), 4),
            "cause": verdict["cause"], "kind": verdict["kind"], "evidence": verdict["evidence"],
            "static_signals": sig, "outcomes": ev.summary(), "known_flaky": known.get(tid),
            "found_by": "suite" if tid in suspects else "targeted",
            "timeline": timeline.get(tid, []),
        })
    flaky.sort(key=lambda f: (f["rank"] or 10 ** 9))

    always_fail = sorted(tid for tid, ev in evidence.items() if ev.total(FAILED) > 0 and ev.total(PASSED) == 0)
    report["runs"] = [r.to_json() for r in runs]
    report["n_tests_executed"] = len(executed_ids)
    report["suite_seconds_original_order"] = round(first.wall_seconds, 2)
    report["test_executions_total"] = sum(len(r.executions) for r in runs)
    report["flaky_tests"] = flaky
    report["consistently_failing"] = always_fail
    report["cause_counts"] = dict(Counter(f["cause"] for f in flaky))
    report["ranking"] = static_rows(limit=200)
    report["prioritisation"] = prioritisation_stats(ranked, durations, flaky, known, executed_ids)
    report["runtime_seconds"] = round(time.time() - t_start, 1)
    log(f"[jitter] done: {len(flaky)} flaky tests confirmed in {report['runtime_seconds']}s")
    return report


def prioritisation_stats(ranked, durations, flaky, known, executed_ids) -> dict:
    """How much rerun time the ML order needs to reach known/confirmed flaky tests vs a random order."""
    ids = [t.test_id for t in ranked if t.test_id in executed_ids]
    if not ids:
        return {}
    d = np.array([max(durations.get(t, 0.0), 1e-3) for t in ids])
    out = {"n_ranked_executed_tests": len(ids), "suite_test_seconds": round(float(d.sum()), 2)}
    for label, positives in (("known_flaky", set(known)), ("confirmed_flaky", {f["test_id"] for f in flaky})):
        mask = np.array([t in positives for t in ids])
        if mask.sum() == 0:
            continue
        stats = {"n": int(mask.sum())}
        for frac in (0.5, 0.8, 1.0):
            n_tests, secs = ranked_cost(d, mask, np.arange(len(ids)), frac)
            rand_secs = expected_random_cost(d, mask, frac)
            k = int(np.ceil(frac * mask.sum()))
            rand_tests = k * (len(ids) + 1) / (mask.sum() + 1)
            stats[f"reach_{int(frac * 100)}pct"] = {
                "ranked_tests": n_tests, "random_expected_tests": round(float(rand_tests), 1),
                "ranked_seconds": round(secs, 2), "random_expected_seconds": round(rand_secs, 2),
            }
        out[label] = stats
    return out


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str))
