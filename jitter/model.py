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
    return (
        frame["n_smells"]
        + 0.5 * frame["n_file_smells"] / 11.0
        + 0.25 * (frame["module_mutable_state"] > 0)
    ).to_numpy()


def _relative_block(frame: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """Recompute within-suite percentile ranks when the artifact expects r_* columns."""
    need = [f for f in feature_names if f.startswith("r_")]
    if not need:
        return frame
    base = [f[2:] for f in need]
    out = frame.copy()
    for b, rname in zip(base, need):
        if b not in out.columns:
            out[rname] = 0.0
            continue
        s = out[b].to_numpy(dtype=float)
        out[rname] = _rank01(s) if len(s) > 1 else 0.5
    return out


class RiskModel:
    """Scores tests by flakiness risk; higher means rerun first."""

    def __init__(self, artifact: Optional[dict]):
        self.artifact = artifact
        self._code = None  # lazy (tokenizer, model, device)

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

    def _code_embed(self, sources: List[str]) -> np.ndarray:
        a = self.artifact or {}
        if not a.get("code_lr") or not a.get("code_model"):
            return np.zeros((len(sources), 0))
        if self._code is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            device = torch.device("cpu")
            tok = AutoTokenizer.from_pretrained(a["code_model"])
            model = AutoModel.from_pretrained(a["code_model"]).to(device).eval()
            self._code = (tok, model, device, torch)
        tok, model, device, torch = self._code
        vecs = []
        with torch.inference_mode():
            for i in range(0, len(sources), 16):
                chunk = sources[i : i + 16] or ["empty"]
                batch = tok(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt")
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
                vecs.append(pooled.cpu().numpy())
        return np.vstack(vecs).astype(np.float32)

    def score_frame(
        self,
        frame: pd.DataFrame,
        token_docs: List[str],
        sources: Optional[List[str]] = None,
    ) -> np.ndarray:
        if not self.artifact:
            return heuristic_score(frame)
        a = self.artifact
        feats = a.get("feature_names", FEATURE_NAMES)
        frame = _relative_block(frame, feats)
        for f in feats:
            if f not in frame.columns:
                frame[f] = 0.0
        X = frame[feats]
        docs = sources if sources is not None else token_docs

        # Calibrated stack path (owns the score when w_stack > 0).
        if a.get("w_stack", 0) > 0 and a.get("stack_calibrator") is not None:
            bx = a["xgb"].predict_proba(X)[:, 1] if a.get("xgb") is not None else np.zeros(len(frame))
            bt = (
                a["lr"].predict_proba(a["vectorizer"].transform(token_docs))[:, 1]
                if a.get("lr") is not None and a.get("vectorizer") is not None
                else np.zeros(len(frame))
            )
            bs = (
                a["svd_lr"].predict_proba(a["code_svd"].transform(docs))[:, 1]
                if a.get("svd_lr") is not None and a.get("code_svd") is not None
                else np.zeros(len(frame))
            )
            meta = pd.DataFrame({"x": bx, "t": bt, "s": bs})
            meta["x_r"] = _rank01(meta["x"].to_numpy())
            meta["t_r"] = _rank01(meta["t"].to_numpy())
            meta["s_r"] = _rank01(meta["s"].to_numpy())
            return a["stack_calibrator"].predict_proba(meta[["x_r", "t_r", "s_r"]].to_numpy())[:, 1]

        parts, weights = [], []
        if a.get("gbm") is not None and a.get("w_gbm", 0) > 0:
            gbm_feats = list(getattr(a["gbm"], "feature_name_", feats))
            use = X[gbm_feats] if set(gbm_feats) <= set(X.columns) else X
            parts.append(_rank01(a["gbm"].predict_proba(use)[:, 1]))
            weights.append(a.get("w_gbm", 1.0))
        if a.get("xgb") is not None and a.get("w_xgb", 0) > 0:
            parts.append(_rank01(a["xgb"].predict_proba(X)[:, 1]))
            weights.append(a.get("w_xgb", 1.0))
        if a.get("vectorizer") is not None and a.get("w_lr", 0) > 0:
            parts.append(_rank01(a["lr"].predict_proba(a["vectorizer"].transform(token_docs))[:, 1]))
            weights.append(a.get("w_lr", 1.0))
        if a.get("ngram_vectorizer") is not None and a.get("w_ngram", 0) > 0:
            parts.append(_rank01(a["ngram_lr"].predict_proba(a["ngram_vectorizer"].transform(docs))[:, 1]))
            weights.append(a.get("w_ngram", 1.0))
        if a.get("code_lr") is not None and a.get("w_code", 0) > 0:
            emb = self._code_embed(list(docs))
            parts.append(_rank01(a["code_lr"].predict_proba(emb)[:, 1]))
            weights.append(a.get("w_code", 1.0))
        if a.get("svd_lr") is not None and a.get("code_svd") is not None and a.get("w_svd", 0) > 0:
            parts.append(_rank01(a["svd_lr"].predict_proba(a["code_svd"].transform(docs))[:, 1]))
            weights.append(a.get("w_svd", 1.0))
        if a.get("w_heuristic", 0) > 0:
            parts.append(_rank01(heuristic_score(frame)))
            weights.append(a["w_heuristic"])
        if not parts:
            return heuristic_score(frame)
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
        return np.sum([wi * p for wi, p in zip(w, parts)], axis=0)

    def score(self, tests: List[TestCase]) -> np.ndarray:
        if not tests:
            return np.zeros(0)
        frame = pd.DataFrame([extract_features(t) for t in tests])
        docs = [tokens(t) for t in tests]
        sources = [(t.source or "")[:2000] or " ".join(docs[i].split()[:80]) for i, t in enumerate(tests)]
        return self.score_frame(frame, docs, sources)
