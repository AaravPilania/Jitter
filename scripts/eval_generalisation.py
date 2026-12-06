"""Held-out generalisation + budget curves for the shipped `xgb_rich` ranker.

Protocols (all splits are by project; no test from an evaluation project is ever seen in training):
  1. grouped_cv      StratifiedGroupKFold(5, seed) over all projects (reproduces the headline protocol).
  2. java_to_python  train on every Java project, evaluate on every Python project.
  3. python_to_java  train on every Python project, evaluate on every Java project.

Baselines scored on exactly the same evaluation projects:
  random (analytic expectation), longest-test-first (loc), smell heuristic (jitter.model.heuristic_score).
History baselines (recency, most-failed) are NOT included: IDoFT has no CI run history, so they
cannot be computed honestly on this corpus.

Outputs: data/results/generalisation.json, docs/figures/budget_curve_cv.png, docs/figures/budget_curve_transfer.png
CIs: bootstrap over projects (2,000 resamples), same as scripts/ranker_common.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from jitter.model import heuristic_score  # noqa: E402
from ranker_common import project_metrics, summarise  # noqa: E402
from sweep_and_verify import BASELINE_CLF, SOURCES, load_frame  # noqa: E402

RESULTS = ROOT / "data" / "results"
FIGS = ROOT / "docs" / "figures"
GRID = np.linspace(0, 1, 101)
MODELS = ["xgb_rich", "heuristic", "loc_longest_first"]


def fit_score(trd: pd.DataFrame, ted: pd.DataFrame, feats: list[str], seed: int) -> np.ndarray:
    spw = float((trd["flaky"] == 0).sum() / max(int(trd["flaky"].sum()), 1))
    p = {**BASELINE_CLF, "scale_pos_weight": spw, "random_state": seed,
         "tree_method": "hist", "eval_metric": "aucpr", "n_jobs": 4}
    return XGBClassifier(**p).fit(trd[feats], trd["flaky"]).predict_proba(ted[feats])[:, 1]


def baseline_scores(ted: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"heuristic": heuristic_score(ted), "loc_longest_first": ted["loc"].to_numpy(dtype=float)}


def recall_curves(df: pd.DataFrame, col: str, rng: np.random.Generator) -> np.ndarray:
    """Per project: share of known flaky tests caught after running the top x% of the ranked suite."""
    out = []
    for _, g in df.groupby("project"):
        y = g["flaky"].to_numpy()
        F, n = int(y.sum()), len(y)
        if F == 0 or F == n:
            continue
        s = g[col].to_numpy() + rng.uniform(0, 1e-9, n)  # random tie-break, same as project_metrics
        hits = np.concatenate([[0], np.cumsum(y[np.argsort(-s, kind="mergesort")])]) / F
        out.append(np.interp(GRID * n, np.arange(n + 1), hits))
    return np.array(out)


def curve_summary(curves: np.ndarray, rng: np.random.Generator, B: int = 2000) -> dict:
    idx = rng.integers(0, len(curves), size=(B, len(curves)))
    boots = curves[idx].mean(1)
    return {"mean": curves.mean(0).tolist(), "lo": np.percentile(boots, 2.5, 0).tolist(),
            "hi": np.percentile(boots, 97.5, 0).tolist(), "n_projects": int(len(curves))}


def paired_delta(a: pd.DataFrame, b: pd.DataFrame, rng: np.random.Generator, B: int = 2000) -> dict:
    """xgb_rich minus baseline, paired by project (negative = xgb_rich needs fewer tests)."""
    j = a.merge(b, on="project", suffixes=("_a", "_b"))
    out = {"n_projects": int(len(j))}
    idx = rng.integers(0, len(j), size=(B, len(j)))
    d = (j["frac_80_a"] - j["frac_80_b"]).to_numpy()
    bd = d[idx].mean(1)
    out["frac_80"] = [float(d.mean()), float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    ua, ub = (j["frac_80_a"] * j["n_a"]).to_numpy(), (j["frac_80_b"] * j["n_b"]).to_numpy()
    br = ua[idx].sum(1) / ub[idx].sum(1)
    out["reruns_ratio_80_vs_baseline"] = [float(ua.sum() / ub.sum()), float(np.percentile(br, 2.5)),
                                          float(np.percentile(br, 97.5))]
    out["share_projects_xgb_better_80"] = float((d < 0).mean())
    out["share_projects_tied_80"] = float((d == 0).mean())
    return out


def evaluate(ev: pd.DataFrame, seed: int) -> dict:
    out = {"metrics": {}, "curves": {}, "paired_vs_xgb_rich": {}}
    pms = {}
    for m in MODELS + ["random"]:
        rng = np.random.default_rng(seed)
        col = m if m != "random" else "_rand"
        if m == "random":
            ev["_rand"] = np.random.default_rng(seed + 99).uniform(size=len(ev))
        pms[m] = project_metrics(ev, col, rng)
        out["metrics"][m] = summarise(pms[m], np.random.default_rng(seed))
        out["curves"][m] = curve_summary(recall_curves(ev, col, np.random.default_rng(seed)),
                                         np.random.default_rng(seed))
    for m in MODELS[1:] + ["random"]:
        out["paired_vs_xgb_rich"][m] = paired_delta(pms["xgb_rich"], pms[m], np.random.default_rng(seed))
    return out


def run(df: pd.DataFrame, feats: list[str], seed: int) -> dict:
    res = {}
    # 1. grouped CV
    t0 = time.time()
    ev = df[["project", "language", "flaky", "loc"]].copy()
    for m in MODELS:
        ev[m] = 0.0
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(cv.split(df, df["flaky"], groups=df["project"])):
        trd, ted = df.iloc[tr], df.iloc[te]
        assert not set(trd["project"]) & set(ted["project"])
        ev.iloc[te, ev.columns.get_loc("xgb_rich")] = fit_score(trd, ted, feats, seed)
        for k, v in baseline_scores(ted).items():
            ev.iloc[te, ev.columns.get_loc(k)] = v
        print(f"[cv seed={seed}] fold {fold} done {time.time() - t0:.0f}s", flush=True)
    res["grouped_cv"] = evaluate(ev, seed)
    res["grouped_cv"]["wall_s"] = round(time.time() - t0, 1)
    # 2/3. cross-language transfer
    for name, src, dst in (("java_to_python", "java", "python"), ("python_to_java", "python", "java")):
        t0 = time.time()
        trd, ted = df[df.language == src], df[df.language == dst]
        assert not set(trd["project"]) & set(ted["project"])
        ev = ted[["project", "language", "flaky", "loc"]].copy()
        ev["xgb_rich"] = fit_score(trd, ted, feats, seed)
        for k, v in baseline_scores(ted).items():
            ev[k] = v
        res[name] = evaluate(ev, seed)
        res[name].update({"train_projects": int(trd.project.nunique()), "train_flaky": int(trd.flaky.sum()),
                          "wall_s": round(time.time() - t0, 1)})
        print(f"[{name} seed={seed}] done {time.time() - t0:.0f}s", flush=True)
    return res


LABEL = {"xgb_rich": "Jitter (xgb_rich)", "heuristic": "Smell heuristic",
         "loc_longest_first": "Longest test first", "random": "Random order"}
COLOR = {"xgb_rich": "#d62728", "heuristic": "#1f77b4", "loc_longest_first": "#7f7f7f", "random": "#000000"}


def plot(res: dict, keys: list[str], titles: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.4), squeeze=False)
    for ax, k, t in zip(axes[0], keys, titles):
        for m in MODELS + ["random"]:
            c = res[k]["curves"][m]
            x = GRID * 100
            ax.plot(x, np.array(c["mean"]) * 100, color=COLOR[m], lw=2.2 if m == "xgb_rich" else 1.4,
                    ls="--" if m == "random" else "-", label=LABEL[m])
            ax.fill_between(x, np.array(c["lo"]) * 100, np.array(c["hi"]) * 100, color=COLOR[m], alpha=0.15)
        ax.axhline(80, color="#bbbbbb", lw=0.8, ls=":")
        n = res[k]["curves"]["xgb_rich"]["n_projects"]
        ax.set_title(f"{t}\n({n} held-out projects, 95% bootstrap band)", fontsize=10)
        ax.set_xlabel("% of suite run (in ranked order)")
        ax.set_ylabel("% of known flaky tests caught (mean over projects)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(alpha=0.25)
    axes[0][0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    t0 = time.time()
    df, feats = load_frame()
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "xgb_rich (BASELINE_CLF from scripts/sweep_and_verify.py, refit per split)",
        "source_text_available": SOURCES.exists(),
        "note": ("idoft_sources.csv.gz absent: source-derived extras fall back to the token column "
                 "(see sweep_and_verify.load_frame)") if not SOURCES.exists() else "full test source used",
        "n_tests": int(len(df)), "n_projects": int(df.project.nunique()),
        "history_baselines": "not computed: IDoFT has no CI run history (recency / most-failed undefined)",
        "seeds": {},
    }
    for s in seeds:
        out["seeds"][str(s)] = run(df, feats, s)
    out["wall_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "generalisation.json").write_text(json.dumps(out, indent=1))
    r0 = out["seeds"][str(seeds[0])]
    plot(r0, ["grouped_cv"], [f"Project-grouped 5-fold CV (seed {seeds[0]})"], FIGS / "budget_curve_cv.png")
    plot(r0, ["java_to_python", "python_to_java"], ["Train Java -> test Python", "Train Python -> test Java"],
         FIGS / "budget_curve_transfer.png")
    for s, r in out["seeds"].items():
        for k in ("grouped_cv", "java_to_python", "python_to_java"):
            for m in MODELS + ["random"]:
                mm = r[k]["metrics"][m]
                print(f"seed={s} {k:15s} {m:18s} frac80={mm['frac_80'][0]:.3f} [{mm['frac_80'][1]:.3f},"
                      f"{mm['frac_80'][2]:.3f}] ratio80={mm['reruns_ratio_80'][0]:.3f} "
                      f"[{mm['reruns_ratio_80'][1]:.3f},{mm['reruns_ratio_80'][2]:.3f}] n={mm['n_projects']}")
            for m, d in r[k]["paired_vs_xgb_rich"].items():
                print(f"seed={s} {k:15s} xgb-{m:18s} dfrac80={d['frac_80'][0]:+.3f} [{d['frac_80'][1]:+.3f},"
                      f"{d['frac_80'][2]:+.3f}] tests_ratio={d['reruns_ratio_80_vs_baseline'][0]:.3f} "
                      f"[{d['reruns_ratio_80_vs_baseline'][1]:.3f},{d['reruns_ratio_80_vs_baseline'][2]:.3f}] "
                      f"better={d['share_projects_xgb_better_80']:.2f} tied={d['share_projects_tied_80']:.2f}")


if __name__ == "__main__":
    main()
