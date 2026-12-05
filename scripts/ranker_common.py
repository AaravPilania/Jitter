"""Shared ranking metrics and helpers for train_ranker / eval_ranker."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from jitter.model import _rank01, heuristic_score
from jitter.static.features import FEATURE_NAMES


def per_project_rank(frame: pd.DataFrame, score_col: str) -> pd.Series:
    return frame.groupby("project")[score_col].transform(
        lambda s: pd.Series(_rank01(s.to_numpy()), index=s.index)
    )


def add_relative_features(df: pd.DataFrame, base: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Within-project percentile ranks of dense features (no label leakage across projects)."""
    cols = list(base) if base is not None else list(FEATURE_NAMES)
    # only rank columns that exist
    cols = [c for c in cols if c in df.columns]
    rel = [f for f in cols if f != "is_java"]
    R = df.groupby("project")[rel].rank(pct=True)
    R.columns = [f"r_{c}" for c in rel]
    out = pd.concat([df.reset_index(drop=True), R.reset_index(drop=True)], axis=1)
    return out, cols + list(R.columns)


def project_metrics(df: pd.DataFrame, score_col: str, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for proj, g in df.groupby("project"):
        y = g["flaky"].to_numpy()
        F, n = int(y.sum()), len(y)
        if F == 0 or F == n:
            continue
        s = g[score_col].to_numpy() + rng.uniform(0, 1e-9, n)
        order = np.argsort(-s, kind="mergesort")
        hits = np.cumsum(y[order])
        row = {
            "project": proj, "language": g["language"].iloc[0], "n": n, "F": F,
            "ap": float(average_precision_score(y, s)), "prevalence": F / n,
            "roc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        }
        for q in (0.5, 0.8, 1.0):
            k = int(np.ceil(q * F))
            pos = int(np.argmax(hits >= k)) + 1
            row[f"frac_{int(q * 100)}"] = pos / n
            row[f"rand_frac_{int(q * 100)}"] = k * (n + 1) / (F + 1) / n
        row["top10_recall"] = float(hits[max(int(np.ceil(0.1 * n)) - 1, 0)] / F)
        rows.append(row)
    return pd.DataFrame(rows)


def boot_ci(values: np.ndarray, rng: np.random.Generator, stat=np.mean, B: int = 2000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return [float("nan")] * 3
    idx = rng.integers(0, len(values), size=(B, len(values)))
    boots = np.array([stat(values[i]) for i in idx])
    return [float(stat(values)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def summarise(pm: pd.DataFrame, rng: np.random.Generator) -> dict:
    out = {"n_projects": int(len(pm)), "n_flaky": int(pm["F"].sum()), "n_tests": int(pm["n"].sum())}
    for col in ("frac_50", "frac_80", "frac_100", "ap", "roc", "top10_recall"):
        if col in pm:
            out[col] = boot_ci(pm[col].to_numpy(), rng)
    for col in ("rand_frac_50", "rand_frac_80", "rand_frac_100", "prevalence"):
        out[col] = float(pm[col].mean()) if col in pm else float("nan")
    n = pm["n"].to_numpy()
    for q in (50, 80):
        used, rand = pm[f"frac_{q}"].to_numpy() * n, pm[f"rand_frac_{q}"].to_numpy() * n
        idx = rng.integers(0, len(pm), size=(2000, len(pm)))
        ratios = used[idx].sum(1) / np.maximum(rand[idx].sum(1), 1e-12)
        out[f"reruns_to_{q}"] = int(used.sum())
        out[f"random_reruns_to_{q}"] = float(rand.sum())
        out[f"reruns_ratio_{q}"] = [
            float(used.sum() / rand.sum()),
            float(np.percentile(ratios, 2.5)),
            float(np.percentile(ratios, 97.5)),
        ]
    out["median_frac_50"] = float(pm["frac_50"].median())
    out["median_frac_80"] = float(pm["frac_80"].median())
    out["share_projects_beating_random_80"] = float((pm["frac_80"] < pm["rand_frac_80"]).mean())
    return out


def pr_curve_points(y: np.ndarray, s: np.ndarray, max_points: int = 200) -> dict:
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y.sum()), 1)
    idx = np.linspace(0, len(y) - 1, num=min(max_points, len(y)), dtype=int)
    return {
        "recall": recall[idx].tolist(),
        "precision": precision[idx].tolist(),
        "ap": float(average_precision_score(y, s)) if y.sum() else 0.0,
        "prevalence": float(y.mean()),
    }


COARSE_CAT = {
    "OD": "order-dependent", "OD-Vic": "order-dependent", "OD-Brit": "order-dependent",
    "NDOD": "order-dependent", "NDOI": "order-dependent",
    "NOD": "non-deterministic", "NIO": "non-idempotent",
    "TD": "timing", "UD": "unordered", "TZD": "timing",
}


def coarse_category(raw: str) -> str | None:
    if not raw or (isinstance(raw, float) and np.isnan(raw)):
        return None
    parts = str(raw).replace(",", ";").split(";")
    labels = []
    for p in parts:
        p = p.strip()
        if not p or p == "ID":
            continue
        labels.append(COARSE_CAT.get(p, "other"))
    if not labels:
        return None
    # majority / first
    return max(set(labels), key=labels.count)


# Merged rare classes for the experimental category classifier.
CAT_MERGE = {
    "order-dependent": "order-dependent",
    "non-deterministic": "non-deterministic",
    "non-idempotent": "non-idempotent",
    "timing": "other",
    "unordered": "other",
    "other": "other",
}


def merged_category(raw: str) -> str | None:
    c = coarse_category(raw)
    return CAT_MERGE.get(c) if c else None


def make_code_svd(seed: int, n_components: int = 64):
    """CPU-cheap code embedding: char TF-IDF → TruncatedSVD (fit inside each CV fold)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=40000, sublinear_tf=True,
        )),
        ("svd", TruncatedSVD(n_components=n_components, random_state=seed)),
    ])
