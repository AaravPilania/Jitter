"""Run `jitter scan` end to end on real IDoFT projects at the commits where flaky tests were reported.

Every attempted project is recorded in results/scans/summary.json, including ones whose build
failed (those scans fall back to static-only mode and say so). Raw CLI output is kept next to each
JSON report as <name>.log.

Usage: python scripts/run_idoft_e2e.py [--only name1,name2] [--lang python|java]
Requires: git; for Python targets `uv` (to provide the interpreter version listed below);
for Java targets Maven and the listed JDK under /usr/lib/jvm.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "scans"
# Trained by scripts/train_ranker.py on IDoFT minus every project below, so rankings here are out-of-sample.
HOLDOUT_MODEL = ROOT / "data" / "models" / "ranker_e2e_holdout.joblib"

TARGETS = [
    # Python (pytest)
    dict(name="freezegun", url="https://github.com/spulec/freezegun", sha="b46da782a7a051081fd51577749cfc0074db0cc6", python="3.8"),
    dict(name="crom", url="https://github.com/thegetty/crom", sha="98bb6be4e32b4c81eb7e0b5e841a915b015abaf0", python="3.8"),
    dict(name="pykicad", url="https://github.com/dvc94ch/pykicad", sha="cdebcaeb4ab6c8903ebecfd0748f826ea406923f", python="3.8"),
    dict(name="easypy", url="https://github.com/weka-io/easypy", sha="9501c3ee03dcb1630e58cbb73b1647056907bcea", python="3.8"),
    dict(name="webssh", url="https://github.com/huashengdun/webssh", sha="51d527fe75a62aed239126a6697749a30baecb30", python="3.8"),
    dict(name="mdutils", url="https://github.com/didix21/mdutils", sha="2ef859ecc1e4f1a3e24f4150c96f61180bc57ceb", python="3.8"),
    dict(name="knack", url="https://github.com/microsoft/knack", sha="dc7b7d857ce3c11b2a3155b81f2470b3b579e7c9", python="3.8"),
    dict(name="eppy", url="https://github.com/santoshphilip/eppy", sha="98e58583dce6c0fcec9c7b1ff1142bae0a67ddc7", python="3.8"),
    dict(name="accessify", url="https://github.com/dmytrostriletskyi/accessify", sha="6b7cf8657ffe18cd6a43c6cfb73b071084f0331e", python="3.8"),
    dict(name="pdir2", url="https://github.com/laike9m/pdir2", sha="ef5e2200074d68e2ca3df4ee441a1b9ea6ca5abc", python="3.8"),
    # Java (Maven)
    dict(name="http-request", url="https://github.com/kevinsawicki/http-request", sha="2d62a3e9da726942a93cf16b6e91c0187e6c0136", module="lib", jdk="8"),
    dict(name="json-iterator", url="https://github.com/json-iterator/java", sha="6925cf4c19d313504b416f58a349a36bf563e0e1", jdk="8"),
    dict(name="visualee", url="https://github.com/Thomas-S-B/visualee", sha="88732d9dbe5031dad9c9f85a4c4b35e5f1551f95", jdk="8"),
    dict(name="ormlite-core", url="https://github.com/j256/ormlite-core", sha="632b87c2a455b8eab4a6c09324e1f166273588d8", jdk="8"),
    dict(name="marine-api", url="https://github.com/ktuukkan/marine-api", sha="af0003847db9ba822f67d4f1dceb8de3fe63250a", jdk="8"),
    dict(name="rrd4j", url="https://github.com/rrd4j/rrd4j", sha="5e0c9c7e138167388721a0620b95526e89fd6059", jdk="8"),
]


def find_python(version: str) -> str:
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("uv is required to provide Python " + version)
    subprocess.run([uv, "python", "install", version], check=True, capture_output=True)
    return subprocess.run([uv, "python", "find", version], check=True, capture_output=True, text=True).stdout.strip()


def summarise(t: dict, report: dict) -> dict:
    flaky = report.get("flaky_tests", [])
    known = report.get("known_flaky") or {}
    return {
        "name": t["name"], "url": t["url"], "sha": t["sha"], "module": t.get("module"),
        "build": report.get("repo", {}).get("build"), "mode": report.get("mode"),
        "setup": report.get("setup"), "toolchain": f"python {t['python']}" if "python" in t else f"JDK {t['jdk']}",
        "n_tests_static": report.get("n_tests_static"), "n_tests_executed": report.get("n_tests_executed"),
        "test_executions": report.get("test_executions_total"), "suite_runs": len(report.get("runs", [])),
        "suite_seconds": report.get("suite_seconds_original_order"),
        "known_flaky": known.get("n", 0), "confirmed_flaky": len(flaky),
        "confirmed_and_known": sum(1 for f in flaky if f.get("known_flaky")),
        "confirmed_not_in_idoft": sum(1 for f in flaky if not f.get("known_flaky")),
        "cause_counts": report.get("cause_counts", {}),
        "consistently_failing": len(report.get("consistently_failing", [])),
        "prioritisation": report.get("prioritisation", {}), "scan_seconds": report.get("runtime_seconds"),
        "stress_skipped": report.get("stress_skipped", []),
    }


def write_summary() -> dict:
    """Rebuild summary.json from whatever per-project reports exist on disk."""
    projects = {}
    for t in TARGETS:
        rp, lp = OUT / f"{t['name']}.json", OUT / f"{t['name']}.log"
        if rp.exists():
            projects[t["name"]] = summarise(t, json.loads(rp.read_text()))
        elif lp.exists():
            projects[t["name"]] = {"name": t["name"], "url": t["url"], "sha": t["sha"], "mode": "error",
                                   "log_tail": lp.read_text()[-1500:]}
    summary = {"projects": projects}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--lang", choices=["python", "java"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        write_summary()
        return
    only = {s for s in args.only.split(",") if s}
    for t in TARGETS:
        if only and t["name"] not in only:
            continue
        if args.lang and (("python" in t) != (args.lang == "python")):
            continue
        existing = OUT / f"{t['name']}.json"
        if existing.exists() and not only:
            print(f"=== {t['name']}: skip (already have {existing.name})", flush=True)
            write_summary()
            continue
        cmd = [sys.executable, "-m", "jitter", "scan", t["url"], "--rev", t["sha"], "--known", "idoft",
               "--model", str(HOLDOUT_MODEL.relative_to(ROOT)),
               "--runs", str(args.runs), "--stress", "cpu,net", "--out", str(OUT / f"{t['name']}.json")]
        env = dict(os.environ)
        if "python" in t:
            cmd += ["--python", find_python(t["python"])]
        else:
            env["JAVA_HOME"] = f"/usr/lib/jvm/java-{t['jdk']}-openjdk-amd64"
            env["PATH"] = f"{env['JAVA_HOME']}/bin:{env['PATH']}"
        if t.get("module"):
            cmd += ["--module", t["module"]]
        print(f"=== {t['name']}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        with open(OUT / f"{t['name']}.log", "w") as logf:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        rp = OUT / f"{t['name']}.json"
        if proc.returncode != 0 and rp.exists():
            rp.unlink()
        s = write_summary()["projects"].get(t["name"], {})
        if s.get("mode") in (None, "error"):
            print(f"    failed (rc={proc.returncode}); see {t['name']}.log", flush=True)
        else:
            print(f"    mode={s['mode']} confirmed={s['confirmed_flaky']} known={s['known_flaky']} "
                  f"overlap={s['confirmed_and_known']} in {wall:.0f}s", flush=True)


if __name__ == "__main__":
    main()
