# Loaded into the *target* project's pytest via ``-p jitter_pytest_plugin``.
# Must stay dependency-free and compatible with old pytest / Python 3.6.
import json
import os
import random

_executions = []
_order = []


def pytest_collection_modifyitems(session, config, items):
    seed = os.environ.get("JITTER_SEED", "")
    if seed == "reverse":
        items.reverse()
    elif seed not in ("", "none"):
        random.Random(int(seed)).shuffle(items)
    select = os.environ.get("JITTER_SELECT_FILE")
    if select and os.path.exists(select):
        with open(select) as fh:
            wanted = [line.strip() for line in fh if line.strip()]
        chosen = []
        seen = set()
        for w in wanted:
            for it in items:
                if (it.nodeid == w or it.nodeid.split("[")[0] == w) and it.nodeid not in seen:
                    chosen.append(it)
                    seen.add(it.nodeid)
        items[:] = chosen
    if os.environ.get("JITTER_DUPLICATE") == "1":
        items[:] = [it for it in items for _ in (0, 1)]
    _order[:] = [it.nodeid for it in items]


def pytest_runtest_logreport(report):
    when = report.when
    outcome = report.outcome
    if getattr(report, "wasxfail", None) is not None:
        outcome = "skipped"
    if when == "setup":
        _executions.append({"id": report.nodeid, "setup": outcome, "call": None, "teardown": None,
                            "duration": float(getattr(report, "duration", 0.0) or 0.0)})
        return
    if not _executions or _executions[-1]["id"] != report.nodeid:
        _executions.append({"id": report.nodeid, "setup": "passed", "call": None, "teardown": None, "duration": 0.0})
    rec = _executions[-1]
    rec[when] = outcome
    rec["duration"] += float(getattr(report, "duration", 0.0) or 0.0)


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("JITTER_REPORT")
    if not path:
        return
    with open(path, "w") as fh:
        json.dump({"order": _order, "executions": _executions, "exitstatus": int(exitstatus)}, fh)
