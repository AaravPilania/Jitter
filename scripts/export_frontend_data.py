"""Copy committed scan + ranking results into frontend/public/data for the UI.

Only copies files that already exist under results/ and data/results/. Never invents numbers.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "scans"
RANK = ROOT / "data" / "results" / "ranker_cv.json"
EVAL = ROOT / "data" / "results" / "ranker_eval.json"
PROBE = ROOT / "data" / "results" / "codebert_probe.json"
DUAL = ROOT / "data" / "results" / "dual_seed_eval.json"
OUT = ROOT / "frontend" / "public" / "data"

# Prefer these for the landing flip-matrix (active scans with confirmed flaky tests).
PREFERRED = ["freezegun", "http-request", "pykicad", "json-iterator", "crom", "ormlite-core",
             "visualee", "easypy", "knack", "webssh", "mdutils", "marine-api", "rrd4j"]


def slim(report: dict) -> dict:
    """Drop bulky per-run execution lists; keep what the UI needs."""
    keep = {k: report[k] for k in (
        "jitter_version", "generated_at", "repo", "host", "model", "n_tests_static", "mode",
        "static_only_reason", "known_flaky", "setup", "n_tests_executed", "suite_seconds_original_order",
        "test_executions_total", "flaky_tests", "consistently_failing", "cause_counts",
        "prioritisation", "runtime_seconds", "stress_skipped",
    ) if k in report}
    keep["runs"] = report.get("runs", [])
    keep["ranking"] = report.get("ranking", [])[:80]
    return keep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((SRC / "summary.json").read_text()) if (SRC / "summary.json").exists() else {"projects": {}}
    # Rebuild from whatever JSONs are on disk so the UI never lags the scans.
    projects = {}
    for path in sorted(SRC.glob("*.json")):
        if path.name == "summary.json":
            continue
        report = json.loads(path.read_text())
        (OUT / path.name).write_text(json.dumps(slim(report), indent=2))
        meta = summary.get("projects", {}).get(path.stem, {})
        projects[path.stem] = {
            "name": path.stem,
            "url": report.get("repo", {}).get("url"),
            "sha": report.get("repo", {}).get("sha"),
            "build": report.get("repo", {}).get("build"),
            "language": report.get("repo", {}).get("language"),
            "mode": report.get("mode"),
            "static_only_reason": report.get("static_only_reason"),
            "n_tests_static": report.get("n_tests_static"),
            "n_tests_executed": report.get("n_tests_executed"),
            "test_executions": report.get("test_executions_total"),
            "suite_runs": len(report.get("runs", [])),
            "known_flaky": (report.get("known_flaky") or {}).get("n", 0),
            "confirmed_flaky": len(report.get("flaky_tests", [])),
            "confirmed_and_known": sum(1 for f in report.get("flaky_tests", []) if f.get("known_flaky")),
            "confirmed_not_in_idoft": sum(1 for f in report.get("flaky_tests", []) if not f.get("known_flaky")),
            "cause_counts": report.get("cause_counts", {}),
            "prioritisation": report.get("prioritisation", {}),
            "scan_seconds": report.get("runtime_seconds"),
            "model": report.get("model"),
            **{k: meta.get(k) for k in ("toolchain", "setup") if k in meta},
        }
    ordered = [n for n in PREFERRED if n in projects] + [n for n in projects if n not in PREFERRED]
    index = {
        "generated_from": "results/scans + data/results/ranker_cv.json",
        "projects": [projects[n] for n in ordered],
        "totals": {
            "projects": len(projects),
            "active": sum(p["mode"] == "active" for p in projects.values()),
            "confirmed_flaky": sum(p["confirmed_flaky"] for p in projects.values()),
            "known_flaky": sum(p["known_flaky"] for p in projects.values()),
            "test_executions": sum(p["test_executions"] or 0 for p in projects.values()),
        },
    }
    (OUT / "index.json").write_text(json.dumps(index, indent=2))
    for src in (RANK, EVAL, PROBE, DUAL):
        if src.exists():
            shutil.copy2(src, OUT / src.name)
    print(f"exported {len(projects)} scans → {OUT}")


if __name__ == "__main__":
    main()
