"""Flakify-style CodeBERT probe on a stratified sample (CPU-feasible).

Requires: python scripts/embed_code.py --model microsoft/codebert-base --sample 8000
Writes: data/results/codebert_probe.json

This is NOT the headline ranking metric (sample only). It answers: do frozen
CodeBERT embeddings separate flaky vs non-flaky better than chance / heuristic
on the same rows?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from jitter.model import heuristic_score  # noqa: E402
from jitter.static.features import FEATURE_NAMES  # noqa: E402

TESTS = ROOT / "data" / "processed" / "idoft_tests.csv.gz"
EMB = ROOT / "data" / "processed" / "codebert-base_embeddings.f16.memmap"
IDX = ROOT / "data" / "processed" / "codebert-base_embeddings.index.json"
OUT = ROOT / "data" / "results" / "codebert_probe.json"


def main():
    if not IDX.exists():
        sys.exit("missing CodeBERT sample embeddings; run scripts/embed_code.py --sample 8000")
    meta = json.loads(IDX.read_text())
    rows = meta.get("row_indices")
    if not rows:
        sys.exit("index has no row_indices — need a --sample run")
    df = pd.read_csv(TESTS, keep_default_na=False)
    emb = np.memmap(EMB, dtype=np.float16, mode="r", shape=(meta["n"], meta["dim"]))
    idx = np.array(rows)
    X = np.asarray(emb[idx], dtype=np.float32)
    sub = df.iloc[idx].reset_index(drop=True)
    y = sub["flaky"].to_numpy()
    groups = sub["project"]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    rows_out = []
    for fold, (tr, te) in enumerate(cv.split(X, y, groups=groups)):
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=0)
        lr.fit(X[tr], y[tr])
        s = lr.predict_proba(X[te])[:, 1]
        h = heuristic_score(sub.iloc[te][FEATURE_NAMES])
        rows_out.append({
            "fold": fold,
            "n": int(len(te)),
            "flaky": int(y[te].sum()),
            "prevalence": float(y[te].mean()),
            "codebert_pr_auc": float(average_precision_score(y[te], s)),
            "codebert_roc_auc": float(roc_auc_score(y[te], s)),
            "heuristic_pr_auc": float(average_precision_score(y[te], h)),
            "heuristic_roc_auc": float(roc_auc_score(y[te], h)),
        })
        print(f"fold {fold}: CodeBERT PR-AUC={rows_out[-1]['codebert_pr_auc']:.3f} "
              f"heur={rows_out[-1]['heuristic_pr_auc']:.3f} prev={rows_out[-1]['prevalence']:.3f}")
    out = {
        "model": meta["model"],
        "sample_size": len(idx),
        "n_flaky_in_sample": int(y.sum()),
        "folds": rows_out,
        "mean_codebert_pr_auc": float(np.mean([r["codebert_pr_auc"] for r in rows_out])),
        "mean_codebert_roc_auc": float(np.mean([r["codebert_roc_auc"] for r in rows_out])),
        "mean_heuristic_pr_auc": float(np.mean([r["heuristic_pr_auc"] for r in rows_out])),
        "mean_prevalence": float(np.mean([r["prevalence"] for r in rows_out])),
        "note": "Grouped CV on a stratified 8k sample. Headline suite-ranking metrics are in ranker_cv.json.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
