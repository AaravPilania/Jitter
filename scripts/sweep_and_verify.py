"""Extended Optuna sweeps (clf + ranking) until frac@80% plateaus, then dual-seed verify.

Protocol (no project leakage):
  1. For each family in {xgb_clf, xgb_ltr}:
       - Optuna rounds of N trials on a 60k stratified subsample (inner 3-fold grouped CV).
       - After each round, evaluate the cumulative-best params with 3-fold grouped CV on
         the FULL table; record frac_80 + bootstrap CI.
       - Stop when TWO consecutive rounds fail to improve beyond CI noise
         (point frac_80 not lower by > 0.25×CI-width, and new upper-CI not < old point).
  2. Dual-seed (0 and 1) 5-fold StratifiedGroupKFold verification of:
       xgb_rich (shipped baseline params), best_clf, best_ltr, best_ltr+train-only priors.
  3. Keep a challenger only if it beats xgb_rich on BOTH seeds on frac_80 AND
     reruns_ratio_80 point estimates, with at least clear/strong CI evidence on each seed.

Writes:
  data/results/dual_seed_eval.json (+ timestamped copy)
  data/results/sweep_log.json (+ timestamped copy)

Usage:
  python scripts/sweep_and_verify.py [--trials-per-round 16] [--max-rounds 6] [--seeds 0,1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier, XGBRanker

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jitter.static.features import FEATURE_NAMES, enrich_frame_extras  # noqa: E402
from ranker_common import add_relative_features, boot_ci, project_metrics, summarise  # noqa: E402

DATA = ROOT / "data" / "processed" / "idoft_tests.csv.gz"
SOURCES = ROOT / "data" / "processed" / "idoft_sources.csv.gz"
RESULTS = ROOT / "data" / "results"

# Shipped v2 baseline (seed-0 Optuna winner used for xgb_rich).
BASELINE_CLF = {
    "n_estimators": 247, "learning_rate": 0.049044551250781936, "max_depth": 3,
    "min_child_weight": 19, "subsample": 0.8087393287000286,
    "colsample_bytree": 0.7073309699952618, "reg_lambda": 0.06218230782016853,
    "reg_alpha": 0.7309155367075054,
}

optuna.logging.set_verbosity(optuna.logging.WARNING)

SMELL_COLS = [c for c in FEATURE_NAMES if c.startswith("m_") or c == "n_smells"]
PRIOR_FEATS = ["prior_lang_rate", "prior_global_rate", "prior_smell_lift", "prior_score"]


def load_frame():
    df = pd.read_csv(DATA, keep_default_na=False)
    df["tokens"] = df["tokens"].astype(str)
    n0 = len(df)
    if SOURCES.exists():
        src = pd.read_csv(SOURCES, keep_default_na=False).drop_duplicates(["project", "test_id"], keep="first")
        df = df.merge(src, on=["project", "test_id"], how="left")
        df["source"] = df["source"].fillna("").astype(str)
        if len(df) != n0:
            raise SystemExit(f"source merge changed row count {n0} → {len(df)}")
    else:
        df["source"] = df["tokens"]
    df = enrich_frame_extras(df)
    df, feats = add_relative_features(df, FEATURE_NAMES)
    return df, feats


def subsample(X, y, groups, seed: int, max_rows: int = 60000):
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


def train_priors(trd: pd.DataFrame) -> dict:
    lang_rate = trd.groupby("language")["flaky"].mean().to_dict()
    global_rate = float(trd["flaky"].mean())
    smell_lift = {}
    for c in SMELL_COLS:
        if c not in trd.columns:
            continue
        on = trd[trd[c] > 0]["flaky"]
        smell_lift[c] = float(on.mean()) if len(on) else global_rate
    return {"lang_rate": lang_rate, "global_rate": global_rate, "smell_lift": smell_lift}


def apply_priors(frame: pd.DataFrame, priors: dict) -> pd.DataFrame:
    out = frame.copy()
    out["prior_lang_rate"] = out["language"].map(priors["lang_rate"]).fillna(priors["global_rate"]).astype(float)
    out["prior_global_rate"] = float(priors["global_rate"])
    # Vectorized mean of active smell lifts (ignore inactive smells).
    lift_sum = np.zeros(len(out), dtype=float)
    lift_n = np.zeros(len(out), dtype=float)
    for c, lift in priors["smell_lift"].items():
        if c not in out.columns:
            continue
        mask = out[c].to_numpy(dtype=float) > 0
        lift_sum[mask] += float(lift)
        lift_n[mask] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        smell = np.where(lift_n > 0, lift_sum / np.maximum(lift_n, 1.0), priors["global_rate"])
    out["prior_smell_lift"] = smell
    out["prior_score"] = 0.5 * out["prior_lang_rate"].to_numpy() + 0.5 * smell
    return out


def _group_sizes(projects: pd.Series) -> np.ndarray:
    return projects.groupby(projects, sort=False).size().to_numpy()


def eval_params_frac(df, feats, params, family: str, seed: int, folds: int = 3) -> dict:
    """Full-table grouped CV for headline metrics of one param set."""
    rng = np.random.default_rng(seed)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = np.zeros(len(df))
    for tr, te in cv.split(df, df["flaky"], groups=df["project"]):
        trd, ted = df.iloc[tr], df.iloc[te]
        if family == "clf":
            spw = float((trd["flaky"] == 0).sum() / max(int(trd["flaky"].sum()), 1))
            p = {**params, "scale_pos_weight": spw, "random_state": seed,
                 "tree_method": "hist", "eval_metric": "aucpr", "n_jobs": 4}
            m = XGBClassifier(**p).fit(trd[feats], trd["flaky"])
            scores[te] = m.predict_proba(ted[feats])[:, 1]
        else:
            tr_s = trd.sort_values("project").reset_index(drop=True)
            p = {**params, "random_state": seed, "tree_method": "hist", "n_jobs": 4}
            # objective must be set
            if "objective" not in p:
                p["objective"] = "rank:pairwise"
            m = XGBRanker(**p)
            m.fit(tr_s[feats], tr_s["flaky"], group=_group_sizes(tr_s["project"]))
            scores[te] = m.predict(ted[feats])
    work = df[["project", "language", "flaky"]].copy()
    work["s"] = scores
    summary = summarise(project_metrics(work, "s", rng), rng)
    return {
        "frac_80": summary["frac_80"],
        "reruns_ratio_80": summary["reruns_ratio_80"],
        "ap": summary["ap"],
        "n_projects": summary["n_projects"],
        "folds": folds,
    }


def improved(new: dict, old: dict) -> bool:
    """True if new frac_80 improves beyond CI noise vs old."""
    nf, of = new["frac_80"], old["frac_80"]
    width = 0.5 * ((nf[2] - nf[1]) + (of[2] - of[1]))
    noise = max(0.003, 0.25 * width)
    point_gain = of[0] - nf[0]  # positive = better
    clear = nf[2] < of[0]  # new upper CI below old point
    return (point_gain > noise) or clear


def suggest_clf(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 700),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }


def suggest_ltr(trial: optuna.Trial) -> dict:
    return {
        "objective": trial.suggest_categorical("objective", ["rank:pairwise", "rank:ndcg"]),
        "n_estimators": trial.suggest_int("n_estimators", 150, 600),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
    }


def sweep_family(df, feats, family: str, seed: int, trials_per_round: int, max_rounds: int) -> dict:
    """Optuna until two consecutive non-improving rounds on full-data frac_80."""
    X, y, groups = subsample(df[feats], df["flaky"], df["project"], seed)
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    print(f"\n=== sweep {family} (subset={len(X)}, trials/round={trials_per_round}, max_rounds={max_rounds}) ===", flush=True)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_clf(trial) if family == "clf" else suggest_ltr(trial)
        scores = []
        for tr, te in inner.split(X, y, groups=groups):
            trd_X, ted_X = X.iloc[tr], X.iloc[te]
            trd_y, ted_y = y.iloc[tr], y.iloc[te]
            if family == "clf":
                spw = float((trd_y == 0).sum() / max(int(trd_y.sum()), 1))
                p = {**params, "scale_pos_weight": spw, "random_state": seed,
                     "tree_method": "hist", "eval_metric": "aucpr", "n_jobs": 4}
                m = XGBClassifier(**p).fit(trd_X, trd_y)
                s = m.predict_proba(ted_X)[:, 1]
            else:
                # need project column for groups — rebuild from groups series
                tr_proj = groups.iloc[tr].reset_index(drop=True)
                order = np.argsort(tr_proj.to_numpy(), kind="mergesort")
                trd_Xo = trd_X.iloc[order]
                trd_yo = trd_y.iloc[order]
                tr_proj_o = tr_proj.iloc[order]
                p = {**params, "random_state": seed, "tree_method": "hist", "n_jobs": 4}
                m = XGBRanker(**p)
                m.fit(trd_Xo, trd_yo, group=_group_sizes(tr_proj_o))
                s = m.predict(ted_X)
            scores.append(average_precision_score(ted_y, s))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    # warm-start baseline-ish
    if family == "clf":
        study.enqueue_trial(dict(BASELINE_CLF))
    else:
        study.enqueue_trial({
            "objective": "rank:pairwise", "n_estimators": 300, "learning_rate": 0.05,
            "max_depth": 4, "min_child_weight": 10, "subsample": 0.8,
            "colsample_bytree": 0.7, "reg_lambda": 1.0, "reg_alpha": 0.1,
        })

    rounds = []
    best_eval = None
    stagnant = 0
    for r in range(1, max_rounds + 1):
        study.optimize(objective, n_trials=trials_per_round, show_progress_bar=False)
        best_params = dict(study.best_params)
        print(f"  round {r}: best inner PR-AUC={study.best_value:.4f} params={best_params}", flush=True)
        ev = eval_params_frac(df, feats, best_params, family, seed=seed, folds=3)
        print(
            f"  round {r}: full 3-fold frac80={ev['frac_80'][0]:.4f} "
            f"[{ev['frac_80'][1]:.4f},{ev['frac_80'][2]:.4f}] "
            f"ratio80={ev['reruns_ratio_80'][0]:.4f}",
            flush=True,
        )
        round_rec = {
            "round": r, "n_trials_cumulative": len(study.trials),
            "best_inner_pr_auc": study.best_value, "best_params": best_params, "full_eval": ev,
        }
        rounds.append(round_rec)
        if best_eval is None:
            best_eval = ev
            best_params_overall = best_params
            stagnant = 0
        elif improved(ev, best_eval):
            best_eval = ev
            best_params_overall = best_params
            stagnant = 0
            print(f"  round {r}: IMPROVED beyond CI noise", flush=True)
        else:
            stagnant += 1
            print(f"  round {r}: no improvement beyond CI noise (stagnant={stagnant})", flush=True)
            if stagnant >= 2:
                print(f"  plateau after {r} rounds", flush=True)
                break

    return {
        "family": family,
        "rounds": rounds,
        "best_params": best_params_overall,
        "best_full_eval": best_eval,
        "n_trials": len(study.trials),
        "stopped_round": rounds[-1]["round"],
        "plateau": stagnant >= 2,
    }


def beats(chal: dict, base: dict) -> dict:
    cf, bf = chal["frac_80"], base["frac_80"]
    cr, br = chal["reruns_ratio_80"], base["reruns_ratio_80"]
    better_frac = cf[0] < bf[0]
    better_ratio = cr[0] < br[0]
    strong_frac = cf[2] < bf[1]
    strong_ratio = cr[2] < br[1]
    clear_frac = cf[2] < bf[0]
    clear_ratio = cr[2] < br[0]
    return {
        "better_frac_point": better_frac,
        "better_ratio_point": better_ratio,
        "strong_ci_frac": strong_frac,
        "strong_ci_ratio": strong_ratio,
        "clear_frac": clear_frac or strong_frac,
        "clear_ratio": clear_ratio or strong_ratio,
        "keep_candidate": bool(
            better_frac and better_ratio and (clear_frac or clear_ratio or strong_frac or strong_ratio)
        ),
    }


def run_verify_seed(df, feats, seed: int, folds: int, clf_params: dict, ltr_params: dict) -> dict:
    rng = np.random.default_rng(seed)
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    names = ["xgb_rich", "xgb_clf_swept", "xgb_ltr", "xgb_ltr_prior"]
    scores = {k: np.zeros(len(df)) for k in names}
    pooled = []

    for fold, (tr, te) in enumerate(cv.split(df, df["flaky"], groups=df["project"])):
        trd, ted = df.iloc[tr].copy(), df.iloc[te].copy()
        priors = train_priors(trd)
        trd_p, ted_p = apply_priors(trd, priors), apply_priors(ted, priors)
        feats_p = feats + PRIOR_FEATS

        # baseline rich
        spw = float((trd["flaky"] == 0).sum() / max(int(trd["flaky"].sum()), 1))
        base_p = {**BASELINE_CLF, "scale_pos_weight": spw, "random_state": seed,
                  "tree_method": "hist", "eval_metric": "aucpr", "n_jobs": 4}
        scores["xgb_rich"][te] = XGBClassifier(**base_p).fit(trd[feats], trd["flaky"]).predict_proba(ted[feats])[:, 1]

        # swept clf
        spw2 = spw
        clf_p = {**clf_params, "scale_pos_weight": spw2, "random_state": seed,
                 "tree_method": "hist", "eval_metric": "aucpr", "n_jobs": 4}
        # drop non-XGB keys if any
        clf_p = {k: v for k, v in clf_p.items() if k != "objective"}
        scores["xgb_clf_swept"][te] = XGBClassifier(**clf_p).fit(trd[feats], trd["flaky"]).predict_proba(ted[feats])[:, 1]

        # LTR
        tr_s = trd.sort_values("project").reset_index(drop=True)
        lp = {**ltr_params, "random_state": seed, "tree_method": "hist", "n_jobs": 4}
        if "objective" not in lp:
            lp["objective"] = "rank:pairwise"
        m = XGBRanker(**lp)
        m.fit(tr_s[feats], tr_s["flaky"], group=_group_sizes(tr_s["project"]))
        scores["xgb_ltr"][te] = m.predict(ted[feats])

        # LTR + priors
        tr_sp = trd_p.sort_values("project").reset_index(drop=True)
        m2 = XGBRanker(**lp)
        m2.fit(tr_sp[feats_p], tr_sp["flaky"], group=_group_sizes(tr_sp["project"]))
        scores["xgb_ltr_prior"][te] = m2.predict(ted_p[feats_p])

        yt = ted["flaky"].to_numpy()
        row = {"fold": fold, "n_flaky": int(yt.sum()), "prevalence": float(yt.mean())}
        for n in names:
            row[f"pr_auc_{n}"] = float(average_precision_score(yt, scores[n][te]))
            row[f"roc_auc_{n}"] = float(roc_auc_score(yt, scores[n][te]))
        pooled.append(row)
        print(
            f"  verify seed={seed} fold={fold}: PR "
            f"rich={row['pr_auc_xgb_rich']:.3f} clf={row['pr_auc_xgb_clf_swept']:.3f} "
            f"ltr={row['pr_auc_xgb_ltr']:.3f} ltr_p={row['pr_auc_xgb_ltr_prior']:.3f}",
            flush=True,
        )

    work = df[["project", "language", "flaky"]].copy()
    for n in names:
        work[n] = scores[n]
    pooled_df = pd.DataFrame(pooled)
    models = {}
    for n in names:
        models[n] = {
            "all": summarise(project_metrics(work, n, rng), rng),
            "pooled_pr_auc": boot_ci(pooled_df[f"pr_auc_{n}"].to_numpy(), rng),
            "pooled_roc_auc": boot_ci(pooled_df[f"roc_auc_{n}"].to_numpy(), rng),
        }
        a = models[n]["all"]
        print(
            f"  seed={seed} {n:>16}: frac80={a['frac_80'][0]:.3f} "
            f"[{a['frac_80'][1]:.3f},{a['frac_80'][2]:.3f}] "
            f"ratio80={a['reruns_ratio_80'][0]:.3f} "
            f"[{a['reruns_ratio_80'][1]:.3f},{a['reruns_ratio_80'][2]:.3f}]",
            flush=True,
        )
    return {"seed": seed, "folds": folds, "models": models, "pooled_folds": pooled}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials-per-round", type=int, default=16)
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--verify-folds", type=int, default=5)
    ap.add_argument("--sweep-seed", type=int, default=0, help="seed used during Optuna sweeps")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    t0 = time.time()

    print("loading…", flush=True)
    df, feats = load_frame()
    print(f"{len(df)} tests / {int(df.flaky.sum())} flaky / {df.project.nunique()} projects / {len(feats)} feats", flush=True)

    sweep_clf = sweep_family(df, feats, "clf", args.sweep_seed, args.trials_per_round, args.max_rounds)
    sweep_ltr = sweep_family(df, feats, "ltr", args.sweep_seed, args.trials_per_round, args.max_rounds)

    print("\n=== dual-seed verification ===", flush=True)
    runs = [
        run_verify_seed(df, feats, seed, args.verify_folds, sweep_clf["best_params"], sweep_ltr["best_params"])
        for seed in seeds
    ]

    challengers = ["xgb_clf_swept", "xgb_ltr", "xgb_ltr_prior"]
    decisions = {}
    for name in challengers:
        per = []
        ok = True
        for run in runs:
            d = beats(run["models"][name]["all"], run["models"]["xgb_rich"]["all"])
            d["seed"] = run["seed"]
            d["baseline_frac_80"] = run["models"]["xgb_rich"]["all"]["frac_80"]
            d["challenger_frac_80"] = run["models"][name]["all"]["frac_80"]
            d["baseline_ratio_80"] = run["models"]["xgb_rich"]["all"]["reruns_ratio_80"]
            d["challenger_ratio_80"] = run["models"][name]["all"]["reruns_ratio_80"]
            per.append(d)
            ok = ok and d["keep_candidate"]
        decisions[name] = {"per_seed": per, "keep": ok}

    keep = [n for n, d in decisions.items() if d["keep"]]
    selected = "xgb_rich"
    if keep:
        def mean_frac(n):
            return float(np.mean([run["models"][n]["all"]["frac_80"][0] for run in runs]))
        selected = min(keep, key=mean_frac)

    stamp_time = datetime.now(timezone.utc)
    out = {
        "generated_at": stamp_time.isoformat(),
        "protocol": {
            "sweep": {
                "trials_per_round": args.trials_per_round,
                "max_rounds": args.max_rounds,
                "plateau_rule": "2 consecutive rounds without frac_80 improvement beyond CI noise",
                "inner": "60k subsample, 3-fold StratifiedGroupKFold, maximize PR-AUC",
                "round_eval": "full-table 3-fold frac_80 + bootstrap CI",
                "sweep_seed": args.sweep_seed,
            },
            "verify": {
                "seeds": seeds,
                "folds": args.verify_folds,
                "splitter": "StratifiedGroupKFold(groups=project, shuffle=True)",
                "bootstrap": 2000,
                "keep_rule": (
                    "challenger must beat xgb_rich on frac_80 AND reruns_ratio_80 point estimates "
                    "on EVERY seed, with clear/strong CI evidence on each seed"
                ),
            },
        },
        "baseline_params": BASELINE_CLF,
        "sweeps": {"clf": sweep_clf, "ltr": sweep_ltr},
        "runs": runs,
        "decisions": decisions,
        "kept_challengers": keep,
        "selected": selected,
        "baseline": "xgb_rich",
        "compute_seconds": round(time.time() - t0, 1),
        "features_n": len(feats),
        "note": (
            "IDoFT has no per-test temporal flake history; prior_* features are train-fold-only "
            "language/smell association rates (no test-label leakage)."
        ),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out, indent=2)
    (RESULTS / "dual_seed_eval.json").write_text(payload)
    stamp = out["generated_at"].replace(":", "").replace("+00:00", "Z")
    stamped = RESULTS / f"dual_seed_eval_{stamp}.json"
    stamped.write_text(payload)
    (RESULTS / "sweep_log.json").write_text(json.dumps({
        "generated_at": out["generated_at"],
        "clf": sweep_clf,
        "ltr": sweep_ltr,
        "compute_seconds": out["compute_seconds"],
    }, indent=2))
    print(f"\nselected={selected} kept={keep} compute={out['compute_seconds']}s")
    print(f"wrote {RESULTS / 'dual_seed_eval.json'} and {stamped.name}")


if __name__ == "__main__":
    main()
