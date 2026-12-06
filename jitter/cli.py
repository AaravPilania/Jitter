"""`jitter` command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .scan import ScanConfig, scan, write_report


def _print_summary(rep: dict) -> None:
    repo = rep["repo"]
    print()
    print("=" * 96)
    print(f"Jitter {rep['jitter_version']}  {repo.get('url') or ''}  @ {str(repo.get('sha') or '')[:12]}  [{repo.get('build')}]")
    print("=" * 96)
    if rep["mode"] == "static-only":
        print(f"MODE: STATIC-ONLY  ({rep['static_only_reason']})")
        print("No tests were executed, so nothing below is a confirmed flaky test; these are risk rankings only.")
        print(f"\n{'rank':>4}  {'risk':>6}  {'static signals':<34} test")
        for row in rep["ranking"][:15]:
            print(f"{row['rank']:>4}  {row['risk']:>6.3f}  {','.join(row['static_signals'])[:34]:<34} {row['test_id']}")
        return
    runs = rep["runs"]
    print(f"MODE: ACTIVE  tests discovered={rep['n_tests_static']}  executed={rep['n_tests_executed']}  "
          f"runs={len(runs)}  test executions={rep['test_executions_total']}  wall={rep['runtime_seconds']}s")
    print(f"ranking model: {rep['model']}")
    if rep.get("known_flaky"):
        print(f"known flaky (from {rep['known_flaky']['source']}): {rep['known_flaky']['n']}")
    flaky = rep["flaky_tests"]
    print(f"\nCONFIRMED FLAKY: {len(flaky)}   causes: {json.dumps(rep['cause_counts'])}")
    if flaky:
        print(f"{'rank':>5}  {'cause':<22} {'kind':<11} {'found':<9} test")
        for f in flaky:
            known = "  [IDoFT:" + f["known_flaky"] + "]" if f.get("known_flaky") else ""
            print(f"{str(f['rank']):>5}  {f['cause']:<22} {f['kind']:<11} {f['found_by']:<9} {f['test_id']}{known}")
            counts = ", ".join(f"{m} {c['failed']}/{c['passed'] + c['failed']}" for m, c in f["outcomes"].items())
            print(f"{'':>7}{f['evidence'][-1]}")
            print(f"{'':>7}failed/runs by mode: {counts}")
    if rep.get("consistently_failing"):
        print(f"\nconsistently failing (broken, not flaky): {len(rep['consistently_failing'])}")
    pri = rep.get("prioritisation", {})
    for label in ("known_flaky", "confirmed_flaky"):
        if label in pri:
            s = pri[label]
            r = s["reach_100pct"]
            print(f"\nprioritisation vs random ({label}, n={s['n']}): reach all in "
                  f"{r['ranked_tests']} ranked tests / {r['ranked_seconds']}s  vs random expected "
                  f"{r['random_expected_tests']} tests / {r['random_expected_seconds']}s")


def _rank(args) -> int:
    cfg = ScanConfig(target=args.target, rev=args.rev, static_only=True, known=None, model_path=args.model)
    rep = scan(cfg, log=lambda m: print(m, file=sys.stderr, flush=True))
    rows = rep["ranking"][: args.top] if args.top else rep["ranking"]
    if args.format == "json":
        text = json.dumps([{k: r[k] for k in ("rank", "test_id", "file", "risk", "static_signals")} for r in rows],
                          indent=2)
    else:
        text = "\n".join(r["test_id"] for r in rows)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"{len(rows)} tests ranked -> {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="jitter", description="Hybrid flaky-test detector")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="detect flaky tests in a repository (path or git URL)")
    s.add_argument("target")
    s.add_argument("--rev", help="commit/branch/tag to check out (URLs only)")
    s.add_argument("--runs", type=int, default=5, help="shuffled-order full-suite runs (default 5)")
    s.add_argument("--rerun-top", type=int, default=25, help="top-risk tests to rerun in a targeted way")
    s.add_argument("--reruns", type=int, default=5, help="targeted reruns per perturbation")
    s.add_argument("--stress", default="cpu", help="comma list of perturbations for targeted reruns: cpu,net or none")
    s.add_argument("--no-repeat", action="store_true", help="skip same-session repeat (non-idempotency check)")
    s.add_argument("--static-only", action="store_true", help="rank tests without executing anything")
    s.add_argument("--budget-minutes", type=float)
    s.add_argument("--module", help="Maven module to test (-pl)")
    s.add_argument("--setup-cmd", help="custom shell command to install the project")
    s.add_argument("--python", help="interpreter used to create the project venv")
    s.add_argument("--current-env", action="store_true",
                   help="run pytest with the given/current interpreter instead of creating a venv")
    s.add_argument("--pytest-arg", action="append", default=[], help="extra argument passed to pytest")
    s.add_argument("--known", help="'idoft' or a file of known flaky test ids, used only for reporting")
    s.add_argument("--model", help="path to a ranker.joblib")
    s.add_argument("--timeout", type=int, default=1800, help="per-run timeout in seconds")
    s.add_argument("--out", default="jitter-report.json")
    s.add_argument("--json", action="store_true", help="print the JSON report to stdout")
    r = sub.add_parser("rank", help="print the risk-ordered test list without executing anything")
    r.add_argument("target")
    r.add_argument("--rev", help="commit/branch/tag to check out (URLs only)")
    r.add_argument("--model", help="path to a ranker.joblib")
    r.add_argument("--top", type=int, help="only the first N tests")
    r.add_argument("--format", choices=("ids", "json"), default="ids",
                   help="ids: one test id per line; json: rank, id, file, risk, signals")
    r.add_argument("--out", help="write here instead of stdout")
    args = ap.parse_args(argv)

    if args.cmd == "rank":
        return _rank(args)

    cfg = ScanConfig(
        target=args.target, rev=args.rev, runs=args.runs, rerun_top=args.rerun_top, reruns=args.reruns,
        stress=tuple(x for x in args.stress.split(",") if x and x != "none"), repeat_in_session=not args.no_repeat,
        static_only=args.static_only, budget_minutes=args.budget_minutes, module=args.module,
        setup_cmd=args.setup_cmd, python=args.python, use_current_env=args.current_env,
        pytest_args=args.pytest_arg, known=args.known,
        model_path=args.model, timeout=args.timeout,
    )
    report = scan(cfg, log=lambda m: print(m, file=sys.stderr, flush=True))
    write_report(report, Path(args.out))
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_summary(report)
        print(f"\nreport written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
