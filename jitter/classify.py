"""Classify confirmed flaky tests from rerun evidence plus static signals."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List

from .runners.base import FAILED, PASSED, RunResult

ORDER_DEPENDENT = "order-dependent"
NON_IDEMPOTENT = "non-idempotent"
TIMING = "timing"
CONCURRENCY = "concurrency"
NETWORK = "network"
RANDOMNESS = "randomness"
RESOURCE = "resource-sensitive"
UNKNOWN_NOD = "non-deterministic (cause unclear)"

STATIC_TO_CAUSE = [
    ("concurrency", CONCURRENCY), ("async_wait", CONCURRENCY), ("network", NETWORK),
    ("randomness", RANDOMNESS), ("sleep", TIMING), ("wall_clock", TIMING),
]


@dataclass
class TestEvidence:
    test_id: str
    by_mode: Dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))

    def add(self, mode: str, outcome: str):
        if outcome in (PASSED, FAILED):
            self.by_mode[mode][outcome] += 1

    def total(self, outcome: str) -> int:
        return sum(c[outcome] for c in self.by_mode.values())

    @property
    def is_flaky(self) -> bool:
        return self.total(PASSED) > 0 and self.total(FAILED) > 0

    def summary(self) -> Dict[str, Dict[str, int]]:
        return {m: {"passed": c[PASSED], "failed": c[FAILED]} for m, c in sorted(self.by_mode.items())}


def mode_of(run: RunResult) -> str:
    if run.order == "repeat-in-session":
        return "repeat-in-session"
    if run.order == "replay":
        return "replay"
    if run.order == "shuffled":
        return "shuffled" if run.stress == "none" else f"shuffled+{run.stress}"
    if run.order == "original":
        base = "original"
    elif run.label.startswith("isolated"):
        base = "isolated"
    else:
        base = "subset"
    return base if run.stress == "none" else f"{base}+{run.stress}"


def collect_evidence(runs: Iterable[RunResult], base_id) -> Dict[str, TestEvidence]:
    ev: Dict[str, TestEvidence] = {}
    for run in runs:
        mode = mode_of(run)
        if run.order == "repeat-in-session":
            seen = Counter()
            for e in run.executions:
                key = base_id(e.test_id)
                seen[key] += 1
                ev.setdefault(key, TestEvidence(key)).add("repeat-1st" if seen[key] == 1 else "repeat-2nd", e.outcome)
            continue
        for e in run.executions:
            key = base_id(e.test_id)
            ev.setdefault(key, TestEvidence(key)).add(mode, e.outcome)
    return ev


def _mixed(c: Counter) -> bool:
    return c[PASSED] > 0 and c[FAILED] > 0


def classify(ev: TestEvidence, static_signals: List[str]) -> Dict[str, object]:
    """Return {"cause", "kind", "evidence"} for a flaky test."""
    m = ev.by_mode
    notes = [f"{mode}: {c[FAILED]} failed / {c[PASSED] + c[FAILED]} runs" for mode, c in sorted(m.items())]
    get = lambda k: m.get(k, Counter())  # noqa: E731
    orig, iso, sub, shuf, replay = get("original"), get("isolated"), get("subset"), get("shuffled"), get("replay")
    first, second = get("repeat-1st"), get("repeat-2nd")
    stress_fail = {k for k, c in m.items() if "+" in k and c[FAILED] > 0}
    plain_fail = sum(c[FAILED] for k, c in m.items() if "+" not in k and not k.startswith("repeat-"))

    others_fail = sum(c[FAILED] for k, c in m.items() if not k.startswith("repeat-"))
    if first[PASSED] > 0 and second[FAILED] > 0 and first[FAILED] == 0 and others_fail == 0:
        return {"cause": NON_IDEMPOTENT, "kind": "NIO", "evidence": notes +
                ["passes on first execution, fails when re-executed in the same session"]}

    # Each of these modes repeats one fixed order, so a flip inside one of them is not order dependence.
    # ("replay" is excluded: it pools replays of several different shuffled orders.)
    if any(_mixed(get(k)) for k in ("original", "isolated", "subset")):
        for signal, cause in STATIC_TO_CAUSE:
            if signal in static_signals:
                return {"cause": cause, "kind": "NOD", "evidence": notes +
                        [f"flips with a fixed order; static signal: {signal}"]}
        return {"cause": UNKNOWN_NOD, "kind": "NOD", "evidence": notes + ["flips with a fixed order"]}

    if stress_fail and plain_fail == 0:
        if any(k.endswith("+net") for k in stress_fail):
            return {"cause": NETWORK, "kind": "NOD", "evidence": notes + ["fails only under injected network delay"]}
        cause = CONCURRENCY if ("concurrency" in static_signals or "async_wait" in static_signals) else TIMING
        return {"cause": cause, "kind": "NOD", "evidence": notes + ["fails only under CPU stress"]}

    if (shuf[FAILED] or sub[FAILED]) and orig[PASSED] and not orig[FAILED] and not iso[FAILED]:
        if not sub[FAILED] and replay[PASSED] and not replay[FAILED]:
            for signal, cause in STATIC_TO_CAUSE:
                if signal in static_signals:
                    return {"cause": cause, "kind": "NOD", "evidence": notes +
                            [f"failing shuffled order did not reproduce on replay; static signal: {signal}"]}
            return {"cause": UNKNOWN_NOD, "kind": "NOD", "evidence": notes +
                    ["failing shuffled order did not reproduce on replay"]}
        how = []
        if replay[FAILED]:
            how.append("reproduced by replaying the failing order")
        if sub[FAILED]:
            how.append("fails deterministically in a fixed subset order")
        where = "passes in the original order" + (" and in isolation" if iso[PASSED] else "")
        return {"cause": ORDER_DEPENDENT, "kind": "OD-victim", "evidence": notes + [
            f"{where}, fails only after certain other tests run first; " + ("; ".join(how) or "replay not run")]}
    if orig[FAILED] and not orig[PASSED] and (shuf[PASSED] or sub[PASSED]):
        if iso[PASSED] and not iso[FAILED]:
            return {"cause": ORDER_DEPENDENT, "kind": "OD-victim", "evidence": notes +
                    ["fails in the original order, passes in isolation and in other orders"]}
        return {"cause": ORDER_DEPENDENT, "kind": "OD-brittle" if iso[FAILED] else "OD", "evidence": notes +
                ["fails in the original order" + (" and in isolation" if iso[FAILED] else "")
                 + ", passes only when other tests run first"]}

    for signal, cause in STATIC_TO_CAUSE:
        if signal in static_signals:
            return {"cause": cause, "kind": "NOD", "evidence": notes + [f"static signal: {signal}"]}
    return {"cause": UNKNOWN_NOD, "kind": "NOD", "evidence": notes}
