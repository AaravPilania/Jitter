"""End-to-end: actually run the fixture suite with shuffled orders and check what Jitter confirms."""
import json
import shutil
from pathlib import Path

import pytest

from jitter.scan import ScanConfig, scan

FIXTURE = Path(__file__).parent / "fixture_projects" / "py_flaky"


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo") / "py_flaky"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".jitter", "__pycache__"))
    cfg = ScanConfig(target=str(repo), runs=6, reruns=4, stress=(), use_current_env=True, known=None)
    return scan(cfg, log=lambda m: None)


def test_scan_runs_actively(report):
    assert report["mode"] == "active"
    assert report["n_tests_executed"] == 5


def test_scan_confirms_each_planted_flaky_test_with_correct_cause(report):
    found = {f["test_id"]: f for f in report["flaky_tests"]}
    assert found["test_order.py::test_a_victim"]["cause"] == "order-dependent"
    assert found["test_order.py::test_a_victim"]["kind"] == "OD-victim"
    assert found["test_nondeterministic.py::test_not_idempotent"]["kind"] == "NIO"


def test_scan_does_not_flag_stable_or_polluter_tests(report):
    found = {f["test_id"] for f in report["flaky_tests"]}
    assert "test_nondeterministic.py::test_stable_arithmetic" not in found
    assert "test_order.py::test_b_polluter" not in found


def test_static_only_mode_is_labelled(tmp_path):
    repo = tmp_path / "py_flaky"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".jitter", "__pycache__"))
    rep = scan(ScanConfig(target=str(repo), static_only=True, known=None), log=lambda m: None)
    assert rep["mode"] == "static-only"
    assert rep["static_only_reason"]
    assert rep["flaky_tests"] == []
    assert len(rep["ranking"]) == 5


def test_rank_cli_outputs_full_risk_order(tmp_path, capsys):
    from jitter.cli import main

    repo = tmp_path / "py_flaky"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(".jitter", "__pycache__"))
    out = tmp_path / "order.txt"
    assert main(["rank", str(repo), "--out", str(out)]) == 0
    ids = out.read_text().split()
    assert len(ids) == 5 and len(set(ids)) == 5
    assert main(["rank", str(repo), "--format", "json", "--top", "2"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["test_id"] for r in rows] == ids[:2]
    assert rows[0]["risk"] >= rows[1]["risk"]
