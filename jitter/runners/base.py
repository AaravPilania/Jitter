"""Common types for test-suite runners."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"


@dataclass
class Execution:
    test_id: str
    outcome: str          # passed | failed | skipped
    duration: float


@dataclass
class RunResult:
    label: str                       # e.g. "original", "shuffle-3", "targeted", "targeted+cpu"
    order: str                       # original | shuffled | fixed-subset
    stress: str = "none"             # none | cpu | net
    seed: Optional[Union[int, str]] = None   # int seed, "reverse", or None for the original order
    executions: List[Execution] = field(default_factory=list)
    wall_seconds: float = 0.0
    returncode: int = 0
    note: str = ""

    def outcomes(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for e in self.executions:
            out.setdefault(e.test_id, []).append(e.outcome)
        return out

    def to_json(self) -> dict:
        return {
            "label": self.label, "order": self.order, "stress": self.stress, "seed": self.seed,
            "wall_seconds": round(self.wall_seconds, 3), "returncode": self.returncode, "note": self.note,
            "n_executions": len(self.executions),
            "n_failed": sum(e.outcome == FAILED for e in self.executions),
        }


class SetupError(RuntimeError):
    pass


def normalise_java_id(classname: str, name: str) -> str:
    name = re.sub(r"\(.*\)$", "", name.strip())
    name = re.sub(r"\[.*\]$", "", name).strip()
    return f"{classname}.{name}"


def parse_junit_xml(paths: Iterable[Path]) -> List[Execution]:
    """Parse JUnit/Surefire/Gradle XML reports into executions."""
    out: List[Execution] = []
    for p in paths:
        try:
            root = ET.parse(p).getroot()
        except (ET.ParseError, OSError):
            continue
        for tc in root.iter("testcase"):
            cls = tc.get("classname") or ""
            name = tc.get("name") or ""
            try:
                dur = float(tc.get("time") or 0.0)
            except ValueError:
                dur = 0.0
            if tc.find("skipped") is not None:
                outcome = SKIPPED
            elif tc.find("failure") is not None or tc.find("error") is not None:
                outcome = FAILED
            else:
                outcome = PASSED
            out.append(Execution(normalise_java_id(cls, name), outcome, dur))
            for tag in ("flakyFailure", "flakyError", "rerunFailure", "rerunError"):
                for _ in tc.findall(tag):
                    out.append(Execution(normalise_java_id(cls, name), FAILED, 0.0))
    return out
