"""Train and evaluate upgraded flakiness-risk rankers on IDoFT (project-grouped CV).

v2 arms (same StratifiedGroupKFold seed / bootstrap CIs as v1 for comparability):
  random, heuristic, hybrid_v1, xgb_tuned (v1 features),
  lgbm_rich, xgb_rich (extra static + relative),
  code_svd (TruncatedSVD char embedding + LR),
  stack_calibrated (OOF ranks of xgb_rich + text + code_svd → LR + isotonic).

Selection: lowest mean frac_80, then reruns_ratio_80.
Writes data/results/ranker_cv.json (and a timestamped copy).

Usage:
  python scripts/train_ranker.py [--folds 5] [--optuna-trials 8] [--seed 0]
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
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jitter.model import heuristic_score  # noqa: E402
from jitter.static.features import (  # noqa: E402
    BASE_FEATURE_NAMES, EXTRA_FEATURE_NAMES, FEATURE_NAMES, enrich_frame_extras,
)
from ranker_common import (  # noqa: E402
    add_relative_features, boot_ci, make_code_svd, merged_category, per_project_rank,
    pr_curve_points, project_metrics, summarise,
)

DATA = ROOT / "data" / "processed" / "idoft_tests.csv.gz"
SOURCES = ROOT / "data" / "processed" / "idoft_sources.csv.gz"
RESULTS = ROOT / "data" / "results"
ASSET = ROOT / "jitter" / "assets" / "ranker.joblib"
HOLDOUT = ROOT / "data" / "models" / "ranker_e2e_holdout.joblib"
CARD = ROOT / "docs" / "MODEL_CARD.md"
PREV_EVAL = ROOT / "data" / "results" / "ranker_eval.json"

# Warm-start from the PR #4 Optuna winners (seed=0); still re-searches with few trials.
PRIOR_LGBM = {
    "n_estimators": 461, "learning_rate": 0.018764955862775795, "num_leaves": 38,
    "min_child_samples": 39, "subsample": 0.6635878334582078,
    "colsample_bytree": 0.5551875705821525, "reg_lambda": 0.9310837957239839,
    "reg_alpha": 0.0032444014897709482,
}
PRIOR_XGB = {
    "n_estimators": 247, "learning_rate": 0.049044551250781936, "max_depth": 3,
    "min_child_weight": 19, "subsample": 0.8087393287000286,
    "colsample_bytree": 0.7073309699952618, "reg_lambda": 0.06218230782016853,
    "reg_alpha": 0.7309155367075054,
}

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_lgbm_v1(seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        class_weight="balanced", random_state=seed, verbosity=-1, n_jobs=4,
    )


def make_text(seed: int):
    vec = TfidfVectorizer(
        min_df=5, max_df=0.5, max_features=30000, sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w\w+\b",
    )
    lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    return vec, lr


def _tune_subset(X, y, groups, seed: int, max_rows: int = 60000):
    if len(X) <= max_rows:
        return X, y, groups
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"project": groups.to_numpy(), "flaky": y.to_numpy()})
    pos = frame.index[frame.flaky == 1].to_numpy().copy()
    neg = frame.index[frame.flaky == 0].to_numpy().copy()
    rng.shuffle(neg)
    take = np.concatenate([pos, neg[: max(0, max_rows - len(pos))]])
    rng.shuffle(take)
    return X.iloc[take], y.iloc[take], groups.iloc[take]


def tune_lgbm(X, y, groups, seed: int, trials: int) -> dict:
    X, y, groups = _tune_subset(X, y, groups, seed)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    print(f"  LGBM Optuna on {len(X)} rows, {trials} trials", flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "class_weight": "balanced", "random_state": seed, "verbosity": -1, "n_jobs": 4,
            "subsample_freq": 1,
        }
        scores = []
        for tr, te in cv.split(X, y, groups=groups):
            m = LGBMClassifier(**params).fit(X.iloc[tr], y.iloc[tr])
            s = m.predict_proba(X.iloc[te])[:, 1]
            scores.append(average_precision_score(y.iloc[te], s))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(PRIOR_LGBM)
    study.optimize(objective, n_trials=max(trials, 1), show_progress_bar=False)
    best = study.best_params
    best.update({"class_weight": "balanced", "random_state": seed, "verbosity": -1, "n_jobs": 4, "subsample_freq": 1})
    return {"params": best, "best_pr_auc": study.best_value, "n_trials": trials, "tune_rows": int(len(X))}


def tune_xgb(X, y, groups, seed: int, trials: int) -> dict:
    X, y, groups = _tune_subset(X, y, groups, seed)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    spw = float((y == 0).sum() / max((y == 1).sum(), 1))
    print(f"  XGB Optuna on {len(X)} rows, {trials} trials", flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "scale_pos_weight": spw, "random_state": seed, "n_jobs": 4,
            "tree_method": "hist", "eval_metric": "aucpr",
        }
        scores = []
        for tr, te in cv.split(X, y, groups=groups):
            m = XGBClassifier(**params).fit(X.iloc[tr], y.iloc[tr])
            s = m.predict_proba(X.iloc[te])[:, 1]
            scores.append(average_precision_score(y.iloc[te], s))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(PRIOR_XGB)
    study.optimize(objective, n_trials=max(trials, 1), show_progress_bar=False)
    best = study.best_params
    best.update({
        "scale_pos_weight": spw, "random_state": seed, "n_jobs": 4,
        "tree_method": "hist", "eval_metric": "aucpr",
    })
    return {"params": best, "best_pr_auc": study.best_value, "n_trials": trials, "tune_rows": int(len(X))}


def fit_artifact(df, feats_v1, feats_rich, best_name, components, seed, desc):
    """Fit the selected model family on all rows for shipping."""
    artifact = {
        "name": f"{best_name} ranker, {desc}",
        "feature_names": feats_rich,
        "selected": best_name,
        "n_train_tests": int(len(df)),
        "n_train_projects": int(df["project"].nunique()),
        "w_gbm": 0.0, "w_xgb": 0.0, "w_lr": 0.0, "w_ngram": 0.0, "w_code": 0.0,
        "w_svd": 0.0, "w_heuristic": 0.0, "w_stack": 0.0,
        "gbm": None, "xgb": None, "vectorizer": None, "lr": None,
        "ngram_vectorizer": None, "ngram_lr": None,
        "code_lr": None, "code_model": None, "code_dim": None,
        "code_svd": None, "svd_lr": None, "stack_meta": None, "stack_calibrator": None,
        "stack_bases": None,
    }
    y = df["flaky"]

    def fit_text():
        vec, lr = make_text(seed)
        lr.fit(vec.fit_transform(df["tokens"]), y)
        artifact["vectorizer"], artifact["lr"] = vec, lr

    def fit_svd():
        pipe = make_code_svd(seed)
        Z = pipe.fit_transform(df["source"])
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
        lr.fit(Z, y)
        artifact["code_svd"], artifact["svd_lr"] = pipe, lr

    if best_name == "heuristic":
        artifact["w_heuristic"] = 1.0
        artifact["feature_names"] = list(BASE_FEATURE_NAMES)
    elif best_name == "hybrid_v1":
        artifact["gbm"] = make_lgbm_v1(seed).fit(df[BASE_FEATURE_NAMES], y)
        artifact["feature_names"] = list(BASE_FEATURE_NAMES)
        fit_text()
        artifact["w_gbm"], artifact["w_lr"] = 0.5, 0.5
    elif best_name == "xgb_tuned":
        artifact["xgb"] = XGBClassifier(**components["xgb_params"]).fit(df[feats_v1], y)
        artifact["feature_names"] = feats_v1
        artifact["w_xgb"] = 1.0
    elif best_name in ("lgbm_rich", "lgbm_tuned"):
        artifact["gbm"] = LGBMClassifier(**components["lgbm_params"]).fit(df[feats_rich], y)
        artifact["feature_names"] = feats_rich
        artifact["w_gbm"] = 1.0
    elif best_name in ("xgb_rich",):
        artifact["xgb"] = XGBClassifier(**components["xgb_params"]).fit(df[feats_rich], y)
        artifact["feature_names"] = feats_rich
        artifact["w_xgb"] = 1.0
    elif best_name == "code_svd":
        fit_svd()
        artifact["feature_names"] = feats_rich
        artifact["w_svd"] = 1.0
    elif best_name == "text":
        fit_text()
        artifact["w_lr"] = 1.0
    elif best_name == "stack_calibrated":
        # Ship the three base scorers + a logistic meta on within-suite ranks, with isotonic calibration.
        artifact["xgb"] = XGBClassifier(**components["xgb_params"]).fit(df[feats_rich], y)
        fit_text()
        fit_svd()
        # Meta fit on full-data base scores (ranking use; CV metrics already use OOF stacking).
        bx = artifact["xgb"].predict_proba(df[feats_rich])[:, 1]
        bt = artifact["lr"].predict_proba(artifact["vectorizer"].transform(df["tokens"]))[:, 1]
        bs = artifact["svd_lr"].predict_proba(artifact["code_svd"].transform(df["source"]))[:, 1]
        meta_df = df[["project"]].copy()
        meta_df["x"], meta_df["t"], meta_df["s"] = bx, bt, bs
        for c in ("x", "t", "s"):
            meta_df[f"{c}_r"] = per_project_rank(meta_df, c)
        Xmeta = meta_df[["x_r", "t_r", "s_r"]].to_numpy()
        meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)
        meta.fit(Xmeta, y)
        # Isotonic calibration on the same matrix (monotone; does not invent labels).
        cal = CalibratedClassifierCV(FrozenEstimator(meta), method="isotonic")
        cal.fit(Xmeta, y)
        artifact["stack_meta"] = meta
        artifact["stack_calibrator"] = cal
        artifact["stack_bases"] = ["xgb_rich", "text", "code_svd"]
        artifact["feature_names"] = feats_rich
        artifact["w_stack"] = 1.0
        artifact["w_xgb"] = 0.0  # stack path owns scoring
    else:
        # Fallback: ship xgb_rich
        artifact["xgb"] = XGBClassifier(**components["xgb_params"]).fit(df[feats_rich], y)
        artifact["feature_names"] = feats_rich
        artifact["w_xgb"] = 1.0
        artifact["selected"] = "xgb_rich"
        artifact["name"] = f"xgb_rich ranker, {desc}"

    keys = ["w_gbm", "w_xgb", "w_lr", "w_ngram", "w_code", "w_svd", "w_heuristic", "w_stack"]
    total = sum(float(artifact.get(k, 0) or 0) for k in keys) or 1.0
    for k in keys:
        artifact[k] = float(artifact.get(k, 0) or 0) / total
    return artifact


def train_category_classifier(df: pd.DataFrame, feats: list[str], seed: int) -> dict:
    """Experimental coarse cause classifier. Merges rare classes; reports weakness honestly."""
    sub = df[df["flaky"] == 1].copy()
    sub["coarse"] = sub["category"].map(merged_category)
    sub = sub.dropna(subset=["coarse"])
    if len(sub) < 50:
        return {"skipped": True, "experimental": True, "reason": "too few labelled flaky categories"}

    # Optional SVD features on the flaky subset only (fit inside each fold).
    le = LabelEncoder()
    y = le.fit_transform(sub["coarse"])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, f1s, f1_weighted = [], [], []
    for tr, te in cv.split(sub, y, groups=sub["project"]):
        trd, ted = sub.iloc[tr], sub.iloc[te]
        pipe = make_code_svd(seed, n_components=32)
        try:
            Ztr = pipe.fit_transform(trd["source"])
            Zte = pipe.transform(ted["source"])
        except Exception:
            Ztr = np.zeros((len(trd), 0))
            Zte = np.zeros((len(ted), 0))
        Xtr = np.hstack([trd[feats].to_numpy(dtype=float), Ztr])
        Xte = np.hstack([ted[feats].to_numpy(dtype=float), Zte])
        m = LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, class_weight="balanced",
            random_state=seed, verbosity=-1, n_jobs=4,
        )
        try:
            m.fit(Xtr, y[tr])
            pred = m.predict(Xte)
        except Exception as e:
            return {"skipped": True, "experimental": True, "reason": str(e)}
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
        f1_weighted.append(f1_score(y[te], pred, average="weighted"))

    macro = float(np.mean(f1s))
    return {
        "skipped": False,
        "experimental": True,
        "status": "experimental — weak macro-F1; active evidence remains cause of record",
        "n_flaky_labelled": int(len(sub)),
        "classes": le.classes_.tolist(),
        "class_counts": {c: int((sub["coarse"] == c).sum()) for c in le.classes_},
        "merge_policy": "timing+unordered+other → other",
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": macro,
        "macro_f1_std": float(np.std(f1s)),
        "weighted_f1_mean": float(np.mean(f1_weighted)),
        "folds": len(accs),
        "features": "static+relative+code_svd(32), class_weight=balanced, merged rare classes",
        "note": (
            "project-grouped CV on IDoFT-labelled flaky tests only. "
            + ("Still weak — do not cite as a product metric." if macro < 0.35
               else "Improved vs prior; still secondary to active classification.")
        ),
    }


def write_model_card(results: dict, artifact_name: str):
    CARD.parent.mkdir(parents=True, exist_ok=True)
    m = results["models"][results["selected"]]["all"]
    prev = results.get("previous_selected_metrics") or {}
    CARD.write_text(f"""# Model card — Jitter flaky-test risk ranker

## Model details
- **Name:** {artifact_name}
- **Selected by:** lowest mean fraction of suite to reach 80% of known flaky tests (project-grouped CV)
- **Training data:** IDoFT py-data + pr-data (ID/NonDex excluded), test source at labelled SHAs
- **Task:** rank tests within a project by flakiness risk so active reruns find flakes earlier
- **Features:** richer static/source signals + within-project relative ranks; char-TF-IDF TruncatedSVD code embedding; optional calibrated stack of XGB + text + SVD
- **Intended use:** `jitter scan` prioritisation only — confirmation still comes from executing the suite

## Metrics (project-grouped StratifiedGroupKFold)
- Projects with ≥1 known flaky: **{m['n_projects']}**
- Mean frac of suite to find 80% known flaky: **{m['frac_80'][0]:.3f}** [{m['frac_80'][1]:.3f}, {m['frac_80'][2]:.3f}] (random {m['rand_frac_80']:.3f})
- Total-reruns ratio vs random @80%: **{m['reruns_ratio_80'][0]:.3f}** [{m['reruns_ratio_80'][1]:.3f}, {m['reruns_ratio_80'][2]:.3f}]
- Per-project AP: **{m['ap'][0]:.3f}** [{m['ap'][1]:.3f}, {m['ap'][2]:.3f}]
- Pooled fold PR-AUC / ROC-AUC: see `data/results/ranker_cv.json`

## vs previous selected (`xgb_tuned` from PR #4)
- Previous ratio@80%: {prev.get('reruns_ratio_80', 'see ranker_eval.json')}
- Previous frac@80%: {prev.get('frac_80', 'see ranker_eval.json')}

## Limitations
- Positive-unlabelled: tests absent from IDoFT are “not known flaky”, not proven stable
- Cross-project PR-AUC is secondary; the headline is *within-project* ranking
- Category classifier is **experimental** and often weak — active flip evidence is the cause of record
- Does not replace active detection

## Reproduce
```bash
python scripts/download_datasets.py
python scripts/build_idoft_dataset.py
python scripts/enrich_idoft_sources.py
python scripts/train_ranker.py --optuna-trials 8
python scripts/eval_ranker.py
```

Generated: {results['generated_at']}
""")


def load_previous_selected() -> dict:
    if not PREV_EVAL.exists():
        return {}
    try:
        e = json.loads(PREV_EVAL.read_text())
        for row in e.get("ablation") or []:
            if row.get("model") == e.get("selected") or row.get("selected"):
                return {
                    "model": row["model"],
                    "frac_80": row["frac_80"],
                    "reruns_ratio_80": row["reruns_ratio_80"],
                    "ap": row.get("ap"),
                    "pooled_pr_auc": row.get("pooled_pr_auc"),
                    "pooled_roc_auc": row.get("pooled_roc_auc"),
                    "generated_at": e.get("generated_at"),
                }
    except Exception:
        return {}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optuna-trials", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(DATA, keep_default_na=False)
    df["tokens"] = df["tokens"].astype(str)
    n_before = len(df)
    if SOURCES.exists():
        src = pd.read_csv(SOURCES, keep_default_na=False).drop_duplicates(["project", "test_id"], keep="first")
        df = df.merge(src, on=["project", "test_id"], how="left")
        df["source"] = df["source"].fillna("").astype(str)
        if len(df) != n_before:
            raise SystemExit(f"source merge changed row count {n_before} → {len(df)}")
    else:
        df["source"] = df["tokens"]

    # Ensure BASE columns exist (CSV already has them); add EXTRA from source.
    missing_base = [c for c in BASE_FEATURE_NAMES if c not in df.columns]
    if missing_base:
        raise SystemExit(f"training table missing base features: {missing_base}")
    df = enrich_frame_extras(df)

    # Rich feature set: BASE+EXTRA + within-project relative ranks (single pass).
    df, feats_rich = add_relative_features(df, FEATURE_NAMES)
    # v1 feature set (PR #4): BASE + relative ranks of BASE only (subset of rich columns).
    feats_v1 = list(BASE_FEATURE_NAMES) + [f"r_{c}" for c in BASE_FEATURE_NAMES if c != "is_java"]
    missing_v1 = [c for c in feats_v1 if c not in df.columns]
    if missing_v1:
        raise SystemExit(f"v1 features missing after relative expand: {missing_v1}")
    print(
        f"{len(df)} tests, {df.flaky.sum()} flaky, {df.project.nunique()} projects; "
        f"feats_v1={len(feats_v1)} feats_rich={len(feats_rich)}",
        flush=True,
    )

    print(f"tuning LightGBM on rich feats ({args.optuna_trials} trials)…", flush=True)
    lgbm_tune = tune_lgbm(df[feats_rich], df["flaky"], df["project"], args.seed, args.optuna_trials)
    print(f"  best PR-AUC={lgbm_tune['best_pr_auc']:.4f}", flush=True)
    print(f"tuning XGBoost on rich feats ({args.optuna_trials} trials)…", flush=True)
    xgb_tune = tune_xgb(df[feats_rich], df["flaky"], df["project"], args.seed, args.optuna_trials)
    print(f"  best PR-AUC={xgb_tune['best_pr_auc']:.4f}", flush=True)

    # v1 XGB params: prior winners with scale_pos_weight on full data
    spw_full = float((df.flaky == 0).sum() / max(int(df.flaky.sum()), 1))
    xgb_v1_params = {
        **PRIOR_XGB,
        "scale_pos_weight": spw_full, "random_state": args.seed, "n_jobs": 4,
        "tree_method": "hist", "eval_metric": "aucpr",
    }

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    model_names = [
        "random", "heuristic", "hybrid_v1", "xgb_tuned",
        "lgbm_rich", "xgb_rich", "text", "code_svd", "stack_calibrated",
    ]
    scores = {k: np.zeros(len(df)) for k in model_names}
    # Store OOF base ranks for stacking pass
    oof_xgb_rich = np.zeros(len(df))
    oof_text = np.zeros(len(df))
    oof_svd = np.zeros(len(df))
    fold_of = np.full(len(df), -1, dtype=int)
    pooled = []

    for fold, (tr, te) in enumerate(cv.split(df, df["flaky"], groups=df["project"])):
        trd, ted = df.iloc[tr], df.iloc[te]
        yt = ted["flaky"].to_numpy()
        fold_of[te] = fold

        # --- baselines / v1 ---
        gbm_v1 = make_lgbm_v1(args.seed).fit(trd[BASE_FEATURE_NAMES], trd["flaky"])
        vec, lr = make_text(args.seed)
        lr.fit(vec.fit_transform(trd["tokens"]), trd["flaky"])
        s_gbm_v1 = gbm_v1.predict_proba(ted[BASE_FEATURE_NAMES])[:, 1]
        s_text = lr.predict_proba(vec.transform(ted["tokens"]))[:, 1]

        xgb_v1 = XGBClassifier(**xgb_v1_params).fit(trd[feats_v1], trd["flaky"])
        s_xgb_v1 = xgb_v1.predict_proba(ted[feats_v1])[:, 1]

        # --- rich GBDTs ---
        gbm = LGBMClassifier(**lgbm_tune["params"]).fit(trd[feats_rich], trd["flaky"])
        xgb = XGBClassifier(**xgb_tune["params"]).fit(trd[feats_rich], trd["flaky"])
        s_lgbm = gbm.predict_proba(ted[feats_rich])[:, 1]
        s_xgb = xgb.predict_proba(ted[feats_rich])[:, 1]

        # --- code SVD embedding (fit on train fold only) ---
        svd = make_code_svd(args.seed)
        Ztr = svd.fit_transform(trd["source"])
        Zte = svd.transform(ted["source"])
        svd_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=args.seed)
        svd_lr.fit(Ztr, trd["flaky"])
        s_svd = svd_lr.predict_proba(Zte)[:, 1]

        scores["random"][te] = rng.uniform(size=len(te))
        scores["heuristic"][te] = heuristic_score(ted[BASE_FEATURE_NAMES])
        scores["text"][te] = s_text
        scores["xgb_tuned"][te] = s_xgb_v1
        scores["lgbm_rich"][te] = s_lgbm
        scores["xgb_rich"][te] = s_xgb
        scores["code_svd"][te] = s_svd
        oof_xgb_rich[te] = s_xgb
        oof_text[te] = s_text
        oof_svd[te] = s_svd

        tmp = ted[["project"]].copy()
        tmp["g"], tmp["t"] = s_gbm_v1, s_text
        tmp["g_r"] = per_project_rank(tmp, "g")
        tmp["t_r"] = per_project_rank(tmp, "t")
        scores["hybrid_v1"][te] = 0.5 * tmp["g_r"] + 0.5 * tmp["t_r"]

        # stack placeholder filled in second pass
        scores["stack_calibrated"][te] = s_xgb  # temporary

        row = {
            "fold": fold, "n_test": int(len(te)), "n_flaky": int(yt.sum()),
            "projects": int(ted.project.nunique()), "prevalence": float(yt.mean()),
        }
        for k in ("heuristic", "hybrid_v1", "xgb_tuned", "lgbm_rich", "xgb_rich", "text", "code_svd"):
            row[f"pr_auc_{k}"] = float(average_precision_score(yt, scores[k][te]))
            row[f"roc_auc_{k}"] = float(roc_auc_score(yt, scores[k][te]))
        pooled.append(row)
        print(
            f"fold {fold}: flaky={yt.sum()} PR "
            f"xgb_v1={row['pr_auc_xgb_tuned']:.3f} xgb_rich={row['pr_auc_xgb_rich']:.3f} "
            f"lgbm_rich={row['pr_auc_lgbm_rich']:.3f} svd={row['pr_auc_code_svd']:.3f}",
            flush=True,
        )

    # --- stacking pass: for each fold, fit meta on OOF of train rows only ---
    print("stacking + isotonic calibration (OOF meta)…", flush=True)
    work_oof = df[["project", "flaky"]].copy()
    work_oof["x"], work_oof["t"], work_oof["s"] = oof_xgb_rich, oof_text, oof_svd
    for c in ("x", "t", "s"):
        work_oof[f"{c}_r"] = per_project_rank(work_oof, c)

    for fold, (tr, te) in enumerate(cv.split(df, df["flaky"], groups=df["project"])):
        Xtr = work_oof.iloc[tr][["x_r", "t_r", "s_r"]].to_numpy()
        ytr = work_oof.iloc[tr]["flaky"].to_numpy()
        Xte = work_oof.iloc[te][["x_r", "t_r", "s_r"]].to_numpy()
        meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed)
        meta.fit(Xtr, ytr)
        cal = CalibratedClassifierCV(FrozenEstimator(meta), method="isotonic")
        cal.fit(Xtr, ytr)
        scores["stack_calibrated"][te] = cal.predict_proba(Xte)[:, 1]
        yt = work_oof.iloc[te]["flaky"].to_numpy()
        pooled[fold]["pr_auc_stack_calibrated"] = float(average_precision_score(yt, scores["stack_calibrated"][te]))
        pooled[fold]["roc_auc_stack_calibrated"] = float(roc_auc_score(yt, scores["stack_calibrated"][te]))
        print(
            f"  stack fold {fold}: PR-AUC={pooled[fold]['pr_auc_stack_calibrated']:.3f}",
            flush=True,
        )

    work = df[["project", "language", "flaky"]].copy()
    for k, v in scores.items():
        work[k] = v

    previous = load_previous_selected()
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": "v2",
        "dataset": {
            "source": "IDoFT (TestingResearchIllinois/idoft) py-data.csv + pr-data.csv",
            "n_tests": int(len(df)), "n_flaky": int(df.flaky.sum()), "n_projects": int(df.project.nunique()),
            "n_projects_with_flaky": int((df.groupby("project").flaky.sum() > 0).sum()),
            "by_language": df.groupby("language").flaky.agg(["sum", "count"])
                .rename(columns={"sum": "flaky", "count": "tests"}).to_dict("index"),
        },
        "cv": {"folds": args.folds, "splitter": "StratifiedGroupKFold(groups=project)", "seed": args.seed},
        "features_v1": feats_v1,
        "features_rich": feats_rich,
        "extra_features": EXTRA_FEATURE_NAMES,
        "tuning": {"lgbm": lgbm_tune, "xgb": xgb_tune, "xgb_v1_params": xgb_v1_params},
        "previous_selected_metrics": previous,
        "pooled_folds": pooled,
        "models": {},
        "compute_seconds": None,
    }

    pooled_df = pd.DataFrame(pooled)
    for name in model_names:
        entry = {}
        for lang in ("all", "python", "java"):
            sub = work if lang == "all" else work[work.language == lang]
            entry[lang] = summarise(project_metrics(sub, name, rng), rng)
        pr_col = f"pr_auc_{name}"
        roc_col = f"roc_auc_{name}"
        if pr_col in pooled_df.columns:
            entry["pooled_pr_auc"] = boot_ci(pooled_df[pr_col].to_numpy(), rng)
            entry["pooled_roc_auc"] = boot_ci(pooled_df[roc_col].to_numpy(), rng)
        else:
            # random may lack pooled PR in loop — compute from OOF
            entry["pooled_pr_auc"] = [
                float(average_precision_score(work["flaky"], work[name])),
                float("nan"), float("nan"),
            ]
            entry["pooled_roc_auc"] = [
                float(roc_auc_score(work["flaky"], work[name])),
                float("nan"), float("nan"),
            ]
        entry["pr_curve"] = pr_curve_points(work["flaky"].to_numpy(), work[name].to_numpy())
        results["models"][name] = entry
        a = entry["all"]
        print(
            f"{name:>18}: frac80={a['frac_80'][0]:.3f} (rand {a['rand_frac_80']:.3f}) "
            f"ratio80={a['reruns_ratio_80'][0]:.3f} AP={a['ap'][0]:.3f} "
            f"PR-AUC={entry['pooled_pr_auc'][0]:.3f}"
        )

    candidates = [n for n in model_names if n != "random"]
    best = min(
        candidates,
        key=lambda k: (
            results["models"][k]["all"]["frac_80"][0],
            results["models"][k]["all"]["reruns_ratio_80"][0],
        ),
    )
    results["selected"] = best
    print(f"selected: {best}")

    components = {
        "lgbm_params": lgbm_tune["params"],
        "xgb_params": xgb_tune["params"],
    }
    artifact = fit_artifact(
        df, feats_v1, feats_rich, best, components, args.seed, "trained on all IDoFT projects",
    )
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ASSET, compress=3)

    try:
        from run_idoft_e2e import TARGETS
        held = {t["url"] for t in TARGETS}
        # TARGETS use github URLs; project column is short names — match by project name keys used in e2e
        held_names = set()
        for t in TARGETS:
            # url like https://github.com/org/name → name
            held_names.add(t["url"].rstrip("/").split("/")[-1])
            held_names.add(t.get("name") or "")
        held_names = {h for h in held_names if h}
        mask = ~df["project"].isin(held_names)
        rest = df.loc[mask].reset_index(drop=True)
        holdout = fit_artifact(
            rest, feats_v1, feats_rich, best, components, args.seed,
            f"trained on IDoFT excluding {len(held_names)} e2e projects",
        )
        holdout["excluded_projects"] = sorted(held_names)
        HOLDOUT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(holdout, HOLDOUT, compress=3)
        results["e2e_holdout_model"] = {"path": str(HOLDOUT.relative_to(ROOT)), "excluded": sorted(held_names)}
    except Exception as e:
        results["e2e_holdout_model"] = {"error": str(e)}

    results["category_classifier"] = train_category_classifier(df, feats_rich, args.seed)
    results["compute_seconds"] = round(time.time() - t0, 1)
    results["baseline_comparison"] = {
        "previous_selected": previous,
        "xgb_tuned_frac_80": results["models"]["xgb_tuned"]["all"]["frac_80"],
        "xgb_tuned_ratio_80": results["models"]["xgb_tuned"]["all"]["reruns_ratio_80"],
        "selected_frac_80": results["models"][best]["all"]["frac_80"],
        "selected_ratio_80": results["models"][best]["all"]["reruns_ratio_80"],
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ranker_cv.json").write_text(json.dumps(results, indent=2))
    stamp = results["generated_at"].replace(":", "").replace("+00:00", "Z")
    (RESULTS / f"ranker_cv_{stamp}.json").write_text(json.dumps(results, indent=2))
    write_model_card(results, artifact["name"])
    print(f"wrote {ASSET} and data/results/ranker_cv.json in {results['compute_seconds']}s")


if __name__ == "__main__":
    main()
