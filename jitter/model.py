"""Flakiness-risk ranking model (trained by scripts/train_ranker.py)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .static.discovery import TestCase
from .static.features import FEATURE_NAMES, extract_features, tokens

DEFAULT_MODEL = Path(__file__).resolve().parent / "assets" / "ranker.joblib"


def _rank01(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return np.ones_like(x, dtype=float)
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(len(x))
    return r / (len(x) - 1)


def heuristic_score(frame: pd.DataFrame) -> np.ndarray:
    """Transparent fallback: number of distinct flakiness smells in the test plus file-level shared state."""
    return (frame["n_smells"] + 0.5 * frame["n_file_smells"] / 11.0 + 0.25 * (frame["module_mutable_state"] > 0)).to_numpy()


class RiskModel:
    """Scores tests by flakiness risk; higher means rerun first."""

    def __init__(self, artifact: Optional[dict]):
        self.artifact = artifact

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "RiskModel":
        path = Path(path) if path else DEFAULT_MODEL
        if not path.exists():
            return cls(None)
        import joblib
        return cls(joblib.load(path))

    @property
    def name(self) -> str:
        if not self.artifact:
            return "heuristic (no trained model found)"
        return self.artifact.get("name", "ranker")

    def score_frame(self, frame: pd.DataFrame, token_docs: List[str]) -> np.ndarray:
        if not self.artifact:
            return heuristic_score(frame)
        a = self.artifact
        X = frame[a["feature_names"]]
        parts, weights = [], []
        if a.get("gbm") is not None:
            parts.append(_rank01(a["gbm"].predict_proba(X)[:, 1]))
            weights.append(a.get("w_gbm", 1.0))
        if a.get("vectorizer") is not None:
            parts.append(_rank01(a["lr"].predict_proba(a["vectorizer"].transform(token_docs))[:, 1]))
            weights.append(a.get("w_lr", 1.0))
        if a.get("w_heuristic", 0) > 0:
            parts.append(_rank01(heuristic_score(frame)))
            weights.append(a["w_heuristic"])
        w = np.asarray(weights) / np.sum(weights)
        return np.sum([wi * p for wi, p in zip(w, parts)], axis=0)

    def score(self, tests: List[TestCase]) -> np.ndarray:
        if not tests:
            return np.zeros(0)
        frame = pd.DataFrame([extract_features(t) for t in tests], columns=FEATURE_NAMES)
        return self.score_frame(frame, [tokens(t) for t in tests])
