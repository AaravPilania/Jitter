from pathlib import Path

import numpy as np

from jitter.model import RiskModel
from jitter.static import discover_tests

FIXTURE = Path(__file__).parent / "fixture_projects" / "py_flaky"


def test_shipped_ranker_scores_every_test():
    model = RiskModel.load()
    tests = discover_tests(FIXTURE, "python")
    scores = model.score(tests)
    assert "IDoFT" in model.name
    assert scores.shape == (len(tests),) and np.isfinite(scores).all()


def test_heuristic_fallback_when_no_artifact(tmp_path):
    model = RiskModel.load(tmp_path / "missing.joblib")
    scores = model.score(discover_tests(FIXTURE, "python"))
    assert np.isfinite(scores).all()
