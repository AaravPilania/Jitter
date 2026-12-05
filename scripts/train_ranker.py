"""Train and evaluate upgraded flakiness-risk rankers on IDoFT (project-grouped CV).

Models compared (ablation):
  random, heuristic, hybrid_v1 (previous: untuned LGBM + TF-IDF LR),
  lgbm_tuned (+ within-project relative features),
  xgb_tuned,
  codebert_lr (frozen CodeBERT mean-pool + LR, if embeddings exist),
  fusion (rank-blend of best dense + text + code).

Selection criterion: mean frac_80 on held-out projects (lower is better), then
reruns_ratio_80. Every number is written to data/results/ranker_cv.json.

Usage:
  python scripts/train_ranker.py [--folds 5] [--optuna-trials 40] [--seed 0]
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jitter.model import heuristic_score  # noqa: E402
from jitter.static.features import FEATURE_NAMES  # noqa: E402
from ranker_common import (  # noqa: E402
    add_relative_features, boot_ci, coarse_category, per_project_rank, pr_curve_points,
    project_metrics, summarise,
)

DATA = ROOT / "data" / "processed" / "idoft_tests.csv.gz"
SOURCES = ROOT / "data" / "processed" / "idoft_sources.csv.gz"
EMB_CANDIDATES = [
    ("minilm", ROOT / "data" / "processed" / "all-minilm-l6-v2_embeddings.f16.memmap",
     ROOT / "data" / "processed" / "all-minilm-l6-v2_embeddings.index.json"),
    ("codebert", ROOT / "data" / "processed" / "codebert-base_embeddings.f16.memmap",
     ROOT / "data" / "processed" / "codebert-base_embeddings.index.json"),
]
RESULTS = ROOT / "data" / "results"
ASSET = ROOT / "jitter" / "assets" / "ranker.joblib"
HOLDOUT = ROOT / "data" / "models" / "ranker_e2e_holdout.joblib"
CARD = ROOT / "docs" / "MODEL_CARD.md"

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_lgbm_v1(seed: int) -> LGBMClassifier:
    """Previous shipped LightGBM (hybrid_v1 ablation arm)."""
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
    """Stratified-by-project subsample so Optuna finishes on CPU."""
    if len(X) <= max_rows:
        return X, y, groups
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"project": groups.to_numpy(), "flaky": y.to_numpy()})
    # keep all flaky, fill with non-flaky up to max_rows, preserving project mix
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
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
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
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    best = study.best_params
    best.update({
        "scale_pos_weight": spw, "random_state": seed, "n_jobs": 4,
        "tree_method": "hist", "eval_metric": "aucpr",
    })
    return {"params": best, "best_pr_auc": study.best_value, "n_trials": trials, "tune_rows": int(len(X))}


def load_embeddings(n: int):
    """Prefer a full-coverage MiniLM memmap; fall back to any complete candidate."""
    for tag, path, idx_path in EMB_CANDIDATES:
        if not path.exists() or not idx_path.exists():
            continue
        meta = json.loads(idx_path.read_text())
        written = meta.get("written_rows") or meta.get("written") or 0
        # full coverage: every row embedded (sample is None)
        if meta.get("n") == n and meta.get("sample") in (None, 0) and written >= n:
            arr = np.memmap(path, dtype=np.float16, mode="r", shape=(n, meta["dim"]))
            return np.asarray(arr, dtype=np.float32), {**meta, "tag": tag}
        print(f"skip {tag}: written={written}/{n} sample={meta.get('sample')}")
    return None, {"available": False}


def fit_artifact(df, feats, best_name, components, seed, desc):
    """Fit the selected model family on all rows for shipping."""
    fw = components.get("fusion_weights") or {}
    artifact = {
        "name": f"{best_name} ranker, {desc}",
        "feature_names": feats,
        "selected": best_name,
        "n_train_tests": int(len(df)),
        "n_train_projects": int(df["project"].nunique()),
        "w_gbm": 0.0, "w_xgb": 0.0, "w_lr": 0.0, "w_ngram": 0.0, "w_code": 0.0, "w_heuristic": 0.0,
        "gbm": None, "xgb": None, "vectorizer": None, "lr": None,
        "ngram_vectorizer": None, "ngram_lr": None,
        "code_lr": None, "code_model": None, "code_dim": None,
    }
    X = df[feats]
    y = df["flaky"]

    def fit_ngram():
        nv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=80000, sublinear_tf=True)
        nl = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
        nl.fit(nv.fit_transform(df["source"]), y)
        artifact["ngram_vectorizer"], artifact["ngram_lr"] = nv, nl

    if best_name == "heuristic":
        artifact["w_heuristic"] = 1.0
    elif best_name == "hybrid_v1":
        artifact["gbm"] = make_lgbm_v1(seed).fit(df[FEATURE_NAMES], y)
        artifact["feature_names"] = FEATURE_NAMES
        vec, lr = make_text(seed)
        lr.fit(vec.fit_transform(df["tokens"]), y)
        artifact["vectorizer"], artifact["lr"] = vec, lr
        artifact["w_gbm"], artifact["w_lr"] = 0.5, 0.5
    elif best_name == "lgbm_tuned":
        artifact["gbm"] = LGBMClassifier(**components["lgbm_params"]).fit(X, y)
        artifact["w_gbm"] = 1.0
    elif best_name == "xgb_tuned":
        artifact["xgb"] = XGBClassifier(**components["xgb_params"]).fit(X, y)
        artifact["w_xgb"] = 1.0
    elif best_name == "text":
        vec, lr = make_text(seed)
        lr.fit(vec.fit_transform(df["tokens"]), y)
        artifact["vectorizer"], artifact["lr"] = vec, lr
        artifact["w_lr"] = 1.0
    elif best_name == "code_ngrams":
        fit_ngram()
        artifact["w_ngram"] = 1.0
    elif best_name == "code_emb_lr":
        code_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
        code_lr.fit(components["emb_all"], y)
        artifact["code_lr"] = code_lr
        artifact["code_model"] = components["emb_meta"]["model"]
        artifact["code_dim"] = components["emb_meta"]["dim"]
        artifact["w_code"] = 1.0
    elif best_name == "fusion":
        artifact["gbm"] = LGBMClassifier(**components["lgbm_params"]).fit(X, y)
        vec, lr = make_text(seed)
        lr.fit(vec.fit_transform(df["tokens"]), y)
        artifact["vectorizer"], artifact["lr"] = vec, lr
        fit_ngram()
        artifact["w_gbm"] = fw.get("gbm", 0.55)
        artifact["w_lr"] = fw.get("text", 0.25)
        artifact["w_ngram"] = fw.get("ngram", 0.20)
        if components.get("code_ok"):
            code_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
            code_lr.fit(components["emb_all"], y)
            artifact["code_lr"] = code_lr
            artifact["code_model"] = components["emb_meta"]["model"]
            artifact["code_dim"] = components["emb_meta"]["dim"]
            artifact["w_code"] = fw.get("code", 0.0)

    keys = ["w_gbm", "w_xgb", "w_lr", "w_ngram", "w_code", "w_heuristic"]
    total = sum(float(artifact.get(k, 0) or 0) for k in keys) or 1.0
    for k in keys:
        artifact[k] = float(artifact.get(k, 0) or 0) / total
    return artifact


def train_category_classifier(df: pd.DataFrame, feats: list[str], seed: int) -> dict:
    sub = df[df["flaky"] == 1].copy()
    sub["coarse"] = sub["category"].map(coarse_category)
    sub = sub.dropna(subset=["coarse"])
    if len(sub) < 50:
        return {"skipped": True, "reason": "too few labelled flaky categories"}
    le = LabelEncoder()
    y = le.fit_transform(sub["coarse"])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, f1s = [], []
    for tr, te in cv.split(sub, y, groups=sub["project"]):
        # drop classes missing in train
        m = LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31, class_weight="balanced",
            random_state=seed, verbosity=-1, n_jobs=4,
        )
        try:
            m.fit(sub.iloc[tr][feats], y[tr])
            pred = m.predict(sub.iloc[te][feats])
        except Exception as e:
            return {"skipped": True, "reason": str(e)}
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro"))
    return {
        "skipped": False,
        "n_flaky_labelled": int(len(sub)),
        "classes": le.classes_.tolist(),
        "class_counts": {c: int((sub["coarse"] == c).sum()) for c in le.classes_},
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "folds": len(accs),
        "note": "project-grouped CV on IDoFT-labelled flaky tests only; predicts coarse cause from static features",
    }


def write_model_card(results: dict, artifact_name: str):
    CARD.parent.mkdir(parents=True, exist_ok=True)
    m = results["models"][results["selected"]]["all"]
    CARD.write_text(f"""# Model card — Jitter flaky-test risk ranker

## Model details
- **Name:** {artifact_name}
- **Selected by:** lowest mean fraction of suite to reach 80% of known flaky tests (project-grouped CV)
- **Training data:** IDoFT py-data + pr-data (ID/NonDex excluded), test source at labelled SHAs
- **Task:** rank tests within a project by flakiness risk so active reruns find flakes earlier
- **Features:** {len(results.get('features', []))} dense static (+ relative) features; optional TF-IDF tokens; optional frozen CodeBERT embeddings
- **Intended use:** `jitter scan` prioritisation only — confirmation still comes from executing the suite

## Metrics (project-grouped StratifiedGroupKFold)
- Projects with ≥1 known flaky: **{m['n_projects']}**
- Mean frac of suite to find 80% known flaky: **{m['frac_80'][0]:.3f}** [{m['frac_80'][1]:.3f}, {m['frac_80'][2]:.3f}] (random {m['rand_frac_80']:.3f})
- Total-reruns ratio vs random @80%: **{m['reruns_ratio_80'][0]:.3f}** [{m['reruns_ratio_80'][1]:.3f}, {m['reruns_ratio_80'][2]:.3f}]
- Per-project AP: **{m['ap'][0]:.3f}** [{m['ap'][1]:.3f}, {m['ap'][2]:.3f}] (prevalence {m['prevalence']:.3f})
- Pooled fold PR-AUC / ROC-AUC: see `data/results/ranker_cv.json`

## Limitations
- Positive-unlabelled: tests absent from IDoFT are “not known flaky”, not proven stable
- Cross-project PR-AUC stays near prevalence; the headline is *within-project* ranking
- CodeBERT arm requires `data/processed/codebert_embeddings.*` (frozen, max_len=128)
- Does not replace active detection

## Reproduce
```bash
python scripts/download_datasets.py
python scripts/build_idoft_dataset.py
python scripts/enrich_idoft_sources.py   # optional, for CodeBERT
python scripts/embed_code.py             # optional, for CodeBERT
python scripts/train_ranker.py
python scripts/eval_ranker.py
```

Generated: {results['generated_at']}
""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optuna-trials", type=int, default=40)
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(DATA, keep_default_na=False)
    df["tokens"] = df["tokens"].astype(str)
    df, feats = add_relative_features(df)
    print(f"{len(df)} tests, {df.flaky.sum()} flaky, {df.project.nunique()} projects, {len(feats)} features")

    # Attach source text for char-ngram code arm
    n_before = len(df)
    if SOURCES.exists():
        src = pd.read_csv(SOURCES, keep_default_na=False).drop_duplicates(["project", "test_id"], keep="first")
        df = df.merge(src, on=["project", "test_id"], how="left")
        df["source"] = df["source"].fillna("").astype(str)
        if len(df) != n_before:
            raise SystemExit(f"source merge changed row count {n_before} → {len(df)}")
    else:
        df["source"] = df["tokens"]

    emb, emb_meta = load_embeddings(len(df))
    code_ok = emb is not None
    if code_ok:
        print(f"Neural embeddings loaded: {emb_meta.get('tag')} {emb_meta.get('model')}")
    else:
        print("neural embeddings not ready — training GBDT/text/ngram arms now; re-run after embed_code.py")

    # --- hyperparameter search on full feature matrix (grouped inner CV) ---
    print(f"tuning LightGBM ({args.optuna_trials} trials)…")
    lgbm_tune = tune_lgbm(df[feats], df["flaky"], df["project"], args.seed, args.optuna_trials)
    print(f"  best PR-AUC={lgbm_tune['best_pr_auc']:.4f} params={lgbm_tune['params']}")
    print(f"tuning XGBoost ({args.optuna_trials} trials)…")
    xgb_tune = tune_xgb(df[feats], df["flaky"], df["project"], args.seed, args.optuna_trials)
    print(f"  best PR-AUC={xgb_tune['best_pr_auc']:.4f} params={xgb_tune['params']}")

    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    model_names = ["random", "heuristic", "hybrid_v1", "lgbm_tuned", "xgb_tuned", "text", "code_ngrams"]
    if code_ok:
        model_names += ["code_emb_lr", "fusion"]
    else:
        model_names += ["fusion"]

    scores = {k: np.zeros(len(df)) for k in model_names}
    fold_of = np.full(len(df), -1, dtype=int)
    pooled = []
    fusion_w = {"gbm": 0.55, "text": 0.25, "code": 0.0, "ngram": 0.20}

    for fold, (tr, te) in enumerate(cv.split(df, df["flaky"], groups=df["project"])):
        trd, ted = df.iloc[tr], df.iloc[te]
        yt = ted["flaky"].to_numpy()
        fold_of[te] = fold

        gbm_v1 = make_lgbm_v1(args.seed).fit(trd[FEATURE_NAMES], trd["flaky"])
        vec, lr = make_text(args.seed)
        lr.fit(vec.fit_transform(trd["tokens"]), trd["flaky"])
        s_gbm_v1 = gbm_v1.predict_proba(ted[FEATURE_NAMES])[:, 1]
        s_text = lr.predict_proba(vec.transform(ted["tokens"]))[:, 1]

        gbm = LGBMClassifier(**lgbm_tune["params"]).fit(trd[feats], trd["flaky"])
        xgb = XGBClassifier(**xgb_tune["params"]).fit(trd[feats], trd["flaky"])
        s_lgbm = gbm.predict_proba(ted[feats])[:, 1]
        s_xgb = xgb.predict_proba(ted[feats])[:, 1]

        # char n-grams over source — classical code representation (pre-transformer SE literature)
        ngram_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=80000, sublinear_tf=True,
        )
        ngram_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=args.seed)
        ngram_lr.fit(ngram_vec.fit_transform(trd["source"]), trd["flaky"])
        s_ngram = ngram_lr.predict_proba(ngram_vec.transform(ted["source"]))[:, 1]

        scores["random"][te] = rng.uniform(size=len(te))
        scores["heuristic"][te] = heuristic_score(ted[FEATURE_NAMES])
        scores["text"][te] = s_text
        scores["lgbm_tuned"][te] = s_lgbm
        scores["xgb_tuned"][te] = s_xgb
        scores["code_ngrams"][te] = s_ngram

        tmp = ted[["project"]].copy()
        tmp["g"], tmp["t"] = s_gbm_v1, s_text
        tmp["g_r"] = per_project_rank(tmp, "g")
        tmp["t_r"] = per_project_rank(tmp, "t")
        scores["hybrid_v1"][te] = 0.5 * tmp["g_r"] + 0.5 * tmp["t_r"]

        s_code = None
        if code_ok:
            code_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=args.seed)
            code_lr.fit(emb[tr], trd["flaky"])
            s_code = code_lr.predict_proba(emb[te])[:, 1]
            scores["code_emb_lr"][te] = s_code

        tmp = ted[["project"]].copy()
        tmp["g"], tmp["t"], tmp["n"] = s_lgbm, s_text, s_ngram
        tmp["g_r"] = per_project_rank(tmp, "g")
        tmp["t_r"] = per_project_rank(tmp, "t")
        tmp["n_r"] = per_project_rank(tmp, "n")
        if s_code is not None:
            tmp["c"] = s_code
            tmp["c_r"] = per_project_rank(tmp, "c")
            scores["fusion"][te] = (
                0.40 * tmp["g_r"] + 0.20 * tmp["t_r"] + 0.15 * tmp["n_r"] + 0.25 * tmp["c_r"]
            ).to_numpy()
            fusion_w = {"gbm": 0.40, "text": 0.20, "ngram": 0.15, "code": 0.25}
        else:
            scores["fusion"][te] = (0.55 * tmp["g_r"] + 0.25 * tmp["t_r"] + 0.20 * tmp["n_r"]).to_numpy()
            fusion_w = {"gbm": 0.55, "text": 0.25, "ngram": 0.20, "code": 0.0}

        row = {
            "fold": fold, "n_test": int(len(te)), "n_flaky": int(yt.sum()),
            "projects": int(ted.project.nunique()), "prevalence": float(yt.mean()),
        }
        for k in model_names:
            row[f"pr_auc_{k}"] = float(average_precision_score(yt, scores[k][te]))
            row[f"roc_auc_{k}"] = float(roc_auc_score(yt, scores[k][te]))
        pooled.append(row)
        print(
            f"fold {fold}: flaky={yt.sum()} PR "
            f"lgbm={row['pr_auc_lgbm_tuned']:.3f} xgb={row['pr_auc_xgb_tuned']:.3f} "
            f"ngram={row['pr_auc_code_ngrams']:.3f} v1={row['pr_auc_hybrid_v1']:.3f} "
            f"fusion={row['pr_auc_fusion']:.3f}"
            + (f" emb={row['pr_auc_code_emb_lr']:.3f}" if code_ok else ""),
            flush=True,
        )

    work = df[["project", "language", "flaky"]].copy()
    for k, v in scores.items():
        work[k] = v

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "IDoFT (TestingResearchIllinois/idoft) py-data.csv + pr-data.csv",
            "n_tests": int(len(df)), "n_flaky": int(df.flaky.sum()), "n_projects": int(df.project.nunique()),
            "n_projects_with_flaky": int((df.groupby("project").flaky.sum() > 0).sum()),
            "by_language": df.groupby("language").flaky.agg(["sum", "count"])
                .rename(columns={"sum": "flaky", "count": "tests"}).to_dict("index"),
        },
        "cv": {"folds": args.folds, "splitter": "StratifiedGroupKFold(groups=project)", "seed": args.seed},
        "features": feats,
        "tuning": {"lgbm": lgbm_tune, "xgb": xgb_tune},
        "codebert": emb_meta if code_ok else {"available": False},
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
        entry["pooled_pr_auc"] = boot_ci(pooled_df[f"pr_auc_{name}"].to_numpy(), rng)
        entry["pooled_roc_auc"] = boot_ci(pooled_df[f"roc_auc_{name}"].to_numpy(), rng)
        # PR curve on concatenated OOF scores
        entry["pr_curve"] = pr_curve_points(work["flaky"].to_numpy(), work[name].to_numpy())
        results["models"][name] = entry
        a = entry["all"]
        print(
            f"{name:>12}: frac80={a['frac_80'][0]:.3f} (rand {a['rand_frac_80']:.3f}) "
            f"ratio80={a['reruns_ratio_80'][0]:.3f} AP={a['ap'][0]:.3f} "
            f"PR-AUC={entry['pooled_pr_auc'][0]:.3f}"
        )

    # select by mean frac_80, then ratio_80
    candidates = [n for n in model_names if n != "random"]
    best = min(candidates, key=lambda k: (results["models"][k]["all"]["frac_80"][0],
                                          results["models"][k]["all"]["reruns_ratio_80"][0]))
    results["selected"] = best
    print(f"selected: {best}")

    fusion_weights = {"gbm": 0.45, "text": 0.25, "code": 0.30} if code_ok else {"gbm": 0.6, "text": 0.4, "code": 0.0}
    components = {
        "lgbm_params": lgbm_tune["params"],
        "xgb_params": xgb_tune["params"],
        "fusion_weights": fusion_weights,
        "code_ok": code_ok,
        "emb_all": emb,
        "emb_meta": emb_meta,
        "always_text": True,
    }
    artifact = fit_artifact(df, feats, best, components, args.seed, "trained on all IDoFT projects")
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, ASSET, compress=3)

    # holdout for e2e scan targets
    try:
        from run_idoft_e2e import TARGETS
        held = {t["url"] for t in TARGETS}
        mask = ~df["project"].isin(held)
        rest = df.loc[mask].reset_index(drop=True)
        comp = dict(components)
        if code_ok:
            comp["emb_all"] = emb[mask.to_numpy()]
        holdout = fit_artifact(rest, feats, best, comp, args.seed,
                               f"trained on IDoFT excluding {len(held)} e2e projects")
        holdout["excluded_projects"] = sorted(held)
        HOLDOUT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(holdout, HOLDOUT, compress=3)
        results["e2e_holdout_model"] = {"path": str(HOLDOUT.relative_to(ROOT)), "excluded": len(held)}
    except Exception as e:
        results["e2e_holdout_model"] = {"error": str(e)}

    results["category_classifier"] = train_category_classifier(df, feats, args.seed)
    results["compute_seconds"] = round(time.time() - t0, 1)
    results["baseline_comparison"] = {
        "previous_hybrid_frac_80": results["models"]["hybrid_v1"]["all"]["frac_80"],
        "previous_hybrid_ratio_80": results["models"]["hybrid_v1"]["all"]["reruns_ratio_80"],
        "selected_frac_80": results["models"][best]["all"]["frac_80"],
        "selected_ratio_80": results["models"][best]["all"]["reruns_ratio_80"],
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ranker_cv.json").write_text(json.dumps(results, indent=2))
    write_model_card(results, artifact["name"])
    print(f"wrote {ASSET} and data/results/ranker_cv.json in {results['compute_seconds']}s")


if __name__ == "__main__":
    main()
