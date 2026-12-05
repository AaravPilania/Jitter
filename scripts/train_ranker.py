"""Train and evaluate Jitter's flakiness-risk ranker on IDoFT (project-grouped CV).

The model's job is prioritisation: order a project's tests so that reruns hit
flaky tests early. We therefore evaluate *within each held-out project*:

  * fraction of the suite that must be rerun (in ranked order) to reach 50% / 80%
    of that project's IDoFT-labelled flaky tests, against the exact expectation for
    a uniformly random order;
  * per-project average precision (AP) against its prevalence;
  * pooled PR-AUC / ROC-AUC on each held-out fold.

All folds are split by project (StratifiedGroupKFold), so no project contributes
tests to both training and evaluation. 95% CIs are bootstrap percentiles over
projects (2,000 resamples).

Usage: python scripts/train_ranker.py [--folds 5] [--seed 0]
Writes: data/results/ranker_cv.json, jitter/assets/ranker.joblib, data/models/ranker_e2e_holdout.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jitter.model import _rank01, heuristic_score  # noqa: E402
from jitter.static.features import FEATURE_NAMES  # noqa: E402

DATA = ROOT / "data" / "processed" / "idoft_tests.csv.gz"
RESULTS = ROOT / "data" / "results"
ASSET = ROOT / "jitter" / "assets" / "ranker.joblib"
HOLDOUT = ROOT / "data" / "models" / "ranker_e2e_holdout.joblib"


def make_gbm(seed: int) -> LGBMClassifier:
    return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          class_weight="balanced", random_state=seed, verbosity=-1, n_jobs=4)


def make_text(seed: int):
    vec = TfidfVectorizer(min_df=5, max_df=0.5, max_features=30000, sublinear_tf=True, binary=False,
                          token_pattern=r"(?u)\b\w\w\w+\b")
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    return vec, lr


def per_project_rank(frame: pd.DataFrame, score_col: str) -> pd.Series:
    return frame.groupby("project")[score_col].transform(lambda s: pd.Series(_rank01(s.to_numpy()), index=s.index))


def project_metrics(df: pd.DataFrame, score_col: str, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for proj, g in df.groupby("project"):
        y = g["flaky"].to_numpy()
        F, n = int(y.sum()), len(y)
        if F == 0 or F == n:
            continue
        s = g[score_col].to_numpy() + rng.uniform(0, 1e-9, n)   # random tie-breaking
        order = np.argsort(-s, kind="mergesort")
        hits = np.cumsum(y[order])
        row = {"project": proj, "language": g["language"].iloc[0], "n": n, "F": F,
               "ap": average_precision_score(y, s), "prevalence": F / n}
        for q in (0.5, 0.8, 1.0):
            k = int(np.ceil(q * F))
            pos = int(np.argmax(hits >= k)) + 1
            row[f"frac_{int(q * 100)}"] = pos / n
            row[f"rand_frac_{int(q * 100)}"] = k * (n + 1) / (F + 1) / n
        row["top10_recall"] = hits[max(int(np.ceil(0.1 * n)) - 1, 0)] / F
        rows.append(row)
    return pd.DataFrame(rows)


def boot_ci(values: np.ndarray, rng: np.random.Generator, stat=np.mean, B: int = 2000):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return [float("nan")] * 3
    idx = rng.integers(0, len(values), size=(B, len(values)))
    boots = np.array([stat(values[i]) for i in idx])
    return [float(stat(values)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def summarise(pm: pd.DataFrame, rng) -> dict:
    out = {"n_projects": int(len(pm)), "n_flaky": int(pm["F"].sum()), "n_tests": int(pm["n"].sum())}
    for col in ("frac_50", "frac_80", "frac_100", "ap", "top10_recall"):
        out[col] = boot_ci(pm[col].to_numpy(), rng)
    for col in ("rand_frac_50", "rand_frac_80", "rand_frac_100", "prevalence"):
        out[col] = float(pm[col].mean())
    n = pm["n"].to_numpy()
    for q in (50, 80):
        used, rand = pm[f"frac_{q}"].to_numpy() * n, pm[f"rand_frac_{q}"].to_numpy() * n
        idx = rng.integers(0, len(pm), size=(2000, len(pm)))
        ratios = used[idx].sum(1) / rand[idx].sum(1)
        out[f"reruns_to_{q}"] = int(used.sum())
        out[f"random_reruns_to_{q}"] = float(rand.sum())
        out[f"reruns_ratio_{q}"] = [float(used.sum() / rand.sum()), float(np.percentile(ratios, 2.5)),
                                    float(np.percentile(ratios, 97.5))]
    out["median_frac_50"] = float(pm["frac_50"].median())
    out["median_frac_80"] = float(pm["frac_80"].median())
    out["share_projects_beating_random_80"] = float((pm["frac_80"] < pm["rand_frac_80"]).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(DATA, keep_default_na=False)
    df["tokens"] = df["tokens"].astype(str)
    print(f"{len(df)} tests, {df.flaky.sum()} flaky, {df.project.nunique()} projects")

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    scores = {k: np.zeros(len(df)) for k in ("random", "heuristic", "gbm", "text", "hybrid")}
    fold_of = np.zeros(len(df), dtype=int)
    pooled = []
    for fold, (tr, te) in enumerate(cv.split(df, df["flaky"], groups=df["project"])):
        trd, ted = df.iloc[tr], df.iloc[te]
        gbm = make_gbm(args.seed).fit(trd[FEATURE_NAMES], trd["flaky"])
        vec, lr = make_text(args.seed)
        lr.fit(vec.fit_transform(trd["tokens"]), trd["flaky"])
        scores["random"][te] = rng.uniform(size=len(te))
        scores["heuristic"][te] = heuristic_score(ted[FEATURE_NAMES])
        scores["gbm"][te] = gbm.predict_proba(ted[FEATURE_NAMES])[:, 1]
        scores["text"][te] = lr.predict_proba(vec.transform(ted["tokens"]))[:, 1]
        fold_of[te] = fold
        yt = ted["flaky"].to_numpy()
        pooled.append({
            "fold": fold, "n_test": int(len(te)), "n_flaky": int(yt.sum()), "projects": int(ted.project.nunique()),
            **{f"pr_auc_{k}": float(average_precision_score(yt, scores[k][te])) for k in ("random", "heuristic", "gbm", "text")},
            **{f"roc_auc_{k}": float(roc_auc_score(yt, scores[k][te])) for k in ("random", "heuristic", "gbm", "text")},
            "prevalence": float(yt.mean()),
        })
        print(f"fold {fold}: test={len(te)} flaky={yt.sum()} PR-AUC gbm={pooled[-1]['pr_auc_gbm']:.3f} "
              f"text={pooled[-1]['pr_auc_text']:.3f} heur={pooled[-1]['pr_auc_heuristic']:.3f} prev={yt.mean():.3f}")

    work = df[["project", "language", "flaky"]].copy()
    for k, v in scores.items():
        work[k] = v
    work["gbm_r"] = per_project_rank(work, "gbm")
    work["text_r"] = per_project_rank(work, "text")
    work["hybrid"] = 0.5 * work["gbm_r"] + 0.5 * work["text_r"]

    results = {"generated_at": datetime.now(timezone.utc).isoformat(), "dataset": {
        "source": "IDoFT (TestingResearchIllinois/idoft) py-data.csv + pr-data.csv, test source fetched at labelled SHAs",
        "n_tests": int(len(df)), "n_flaky": int(df.flaky.sum()), "n_projects": int(df.project.nunique()),
        "by_language": df.groupby("language").flaky.agg(["sum", "count"]).rename(
            columns={"sum": "flaky", "count": "tests"}).to_dict("index"),
        "n_projects_with_flaky": int((df.groupby("project").flaky.sum() > 0).sum()),
    }, "cv": {"folds": args.folds, "splitter": "StratifiedGroupKFold(groups=project)", "seed": args.seed},
        "features": FEATURE_NAMES, "pooled_folds": pooled, "models": {}}

    pooled_df = pd.DataFrame(pooled)
    for name in ("random", "heuristic", "gbm", "text", "hybrid"):
        entry = {}
        for lang in ("all", "python", "java"):
            sub = work if lang == "all" else work[work.language == lang]
            entry[lang] = summarise(project_metrics(sub, name, rng), rng)
        if name != "hybrid":
            entry["pooled_pr_auc"] = boot_ci(pooled_df[f"pr_auc_{name}"].to_numpy(), rng)
            entry["pooled_roc_auc"] = boot_ci(pooled_df[f"roc_auc_{name}"].to_numpy(), rng)
        else:
            vals = [average_precision_score(work.flaky[fold_of == f], work.hybrid[fold_of == f]) for f in range(args.folds)]
            rocs = [roc_auc_score(work.flaky[fold_of == f], work.hybrid[fold_of == f]) for f in range(args.folds)]
            entry["pooled_pr_auc"] = boot_ci(np.array(vals), rng)
            entry["pooled_roc_auc"] = boot_ci(np.array(rocs), rng)
        results["models"][name] = entry
        a = entry["all"]
        print(f"{name:>9}: rerun {a['frac_50'][0]:.3f} of suite to find 50% (random {a['rand_frac_50']:.3f}), "
              f"80%: {a['frac_80'][0]:.3f} (random {a['rand_frac_80']:.3f}), per-project AP {a['ap'][0]:.3f} "
              f"(prev {a['prevalence']:.3f}), pooled PR-AUC {entry['pooled_pr_auc'][0]:.3f}, "
              f"total reruns vs random 50%: {a['reruns_ratio_50'][0]:.3f} 80%: {a['reruns_ratio_80'][0]:.3f}")

    best = min(("heuristic", "gbm", "text", "hybrid"), key=lambda k: results["models"][k]["all"]["frac_80"][0])
    results["selected"] = best
    print(f"selected by mean fraction-to-80% on CV: {best}")

    artifact, gbm, vec, lr = fit_artifact(df, best, args.seed, "trained on all IDoFT projects")
    artifact["trained_on"] = results["dataset"]
    imp = sorted(zip(FEATURE_NAMES, gbm.booster_.feature_importance("gain")), key=lambda x: -x[1])
    results["gbm_gain_importance_top15"] = [(f, float(v)) for f, v in imp[:15]]
    vocab = np.array(vec.get_feature_names_out())
    results["vocabulary_top_flaky_tokens"] = vocab[np.argsort(-lr.coef_[0])[:30]].tolist()
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ASSET, compress=3)

    # The end-to-end scans (scripts/run_idoft_e2e.py) run on IDoFT projects, so they use a model that
    # never saw those projects; otherwise their prioritisation numbers would be in-sample.
    from run_idoft_e2e import TARGETS
    held = {t["url"] for t in TARGETS}
    rest = df[~df["project"].isin(held)]
    holdout, *_ = fit_artifact(rest, best, args.seed,
                               f"trained on IDoFT excluding the {len(held)} end-to-end projects")
    holdout["excluded_projects"] = sorted(held)
    HOLDOUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(holdout, HOLDOUT, compress=3)
    results["e2e_holdout_model"] = {"path": str(HOLDOUT.relative_to(ROOT)), "excluded_projects": sorted(held),
                                    "excluded_tests": int(len(df) - len(rest))}

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ranker_cv.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {ASSET} ({ASSET.stat().st_size // 1024} KB), {HOLDOUT.name} and data/results/ranker_cv.json "
          f"in {time.time() - t0:.0f}s")


def fit_artifact(df: pd.DataFrame, best: str, seed: int, desc: str):
    gbm = make_gbm(seed).fit(df[FEATURE_NAMES], df["flaky"])
    vec, lr = make_text(seed)
    lr.fit(vec.fit_transform(df["tokens"]), df["flaky"])
    weights = {"heuristic": (0, 0, 1), "gbm": (1, 0, 0), "text": (0, 1, 0), "hybrid": (0.5, 0.5, 0)}[best]
    artifact = {
        "name": f"{best} ranker (LightGBM on static features + TF-IDF vocabulary LR), {desc}",
        "feature_names": FEATURE_NAMES,
        "gbm": gbm if weights[0] else None, "w_gbm": weights[0],
        "vectorizer": vec if weights[1] else None, "lr": lr if weights[1] else None, "w_lr": weights[1],
        "w_heuristic": weights[2], "selected": best,
        "n_train_tests": int(len(df)), "n_train_projects": int(df["project"].nunique()),
    }
    return artifact, gbm, vec, lr


if __name__ == "__main__":
    main()
