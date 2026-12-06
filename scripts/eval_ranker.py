"""Re-evaluate a saved ranker_cv.json into ablation + timestamped eval JSON.

Writes:
  data/results/ranker_eval.json
  data/results/ranker_eval_<timestamp>.json
  frontend/public/data/ranker_eval.json (+ ranker_cv.json)

Usage: python scripts/eval_ranker.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CV = ROOT / "data" / "results" / "ranker_cv.json"
OUT = ROOT / "data" / "results" / "ranker_eval.json"
FRONT = ROOT / "frontend" / "public" / "data"


def fmt_ci(xs):
    if not xs or xs[0] != xs[0]:
        return "—"
    return f"{xs[0]:.3f} [{xs[1]:.3f}, {xs[2]:.3f}]"


def main():
    if not CV.exists():
        sys.exit(f"missing {CV}; run scripts/train_ranker.py first")
    r = json.loads(CV.read_text())
    rows = []
    order = [
        "random", "heuristic", "hybrid_v1", "text", "code_ngrams", "code_svd",
        "lgbm_tuned", "lgbm_rich", "xgb_tuned", "xgb_rich",
        "code_emb_lr", "codebert_lr", "fusion", "stack_calibrated",
    ]
    for name in order:
        if name not in r["models"]:
            continue
        m = r["models"][name]["all"]
        rows.append({
            "model": name,
            "selected": name == r.get("selected"),
            "frac_80": m["frac_80"],
            "rand_frac_80": m["rand_frac_80"],
            "reruns_ratio_80": m["reruns_ratio_80"],
            "frac_50": m["frac_50"],
            "reruns_ratio_50": m["reruns_ratio_50"],
            "ap": m["ap"],
            "roc": m.get("roc"),
            "pooled_pr_auc": r["models"][name]["pooled_pr_auc"],
            "pooled_roc_auc": r["models"][name]["pooled_roc_auc"],
            "n_projects": m["n_projects"],
            "pr_curve": r["models"][name].get("pr_curve"),
        })
        print(
            f"{name:>18}  frac80={fmt_ci(m['frac_80'])}  ratio80={fmt_ci(m['reruns_ratio_80'])}  "
            f"AP={fmt_ci(m['ap'])}  PR-AUC={fmt_ci(r['models'][name]['pooled_pr_auc'])}"
            + ("  ← selected" if name == r.get("selected") else "")
        )

    prev = r.get("previous_selected_metrics") or {}
    out = {
        "generated_at": r["generated_at"],
        "version": r.get("version", "v2"),
        "selected": r["selected"],
        "compute_seconds": r.get("compute_seconds"),
        "baseline_comparison": r.get("baseline_comparison"),
        "previous_selected_metrics": prev,
        "old_vs_new": {
            "old": {
                "model": prev.get("model", "xgb_tuned"),
                "frac_80": prev.get("frac_80"),
                "reruns_ratio_80": prev.get("reruns_ratio_80"),
                "pooled_pr_auc": prev.get("pooled_pr_auc"),
                "pooled_roc_auc": prev.get("pooled_roc_auc"),
                "source": "committed PR #4 ranker_eval.json",
            },
            "new": {
                "model": r["selected"],
                "frac_80": r["models"][r["selected"]]["all"]["frac_80"],
                "reruns_ratio_80": r["models"][r["selected"]]["all"]["reruns_ratio_80"],
                "pooled_pr_auc": r["models"][r["selected"]]["pooled_pr_auc"],
                "pooled_roc_auc": r["models"][r["selected"]]["pooled_roc_auc"],
                "ap": r["models"][r["selected"]]["all"]["ap"],
            },
            "same_run_xgb_tuned": {
                "frac_80": r["models"].get("xgb_tuned", {}).get("all", {}).get("frac_80"),
                "reruns_ratio_80": r["models"].get("xgb_tuned", {}).get("all", {}).get("reruns_ratio_80"),
                "pooled_pr_auc": r["models"].get("xgb_tuned", {}).get("pooled_pr_auc"),
                "pooled_roc_auc": r["models"].get("xgb_tuned", {}).get("pooled_roc_auc"),
            },
        },
        "category_classifier": r.get("category_classifier"),
        "codebert": r.get("codebert"),
        "tuning": r.get("tuning"),
        "ablation": rows,
        "dataset": r.get("dataset"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out, indent=2)
    OUT.write_text(payload)
    stamp = r["generated_at"].replace(":", "").replace("+00:00", "Z")
    stamped = ROOT / "data" / "results" / f"ranker_eval_{stamp}.json"
    stamped.write_text(payload)
    FRONT.mkdir(parents=True, exist_ok=True)
    (FRONT / "ranker_eval.json").write_text(payload)
    shutil.copy2(CV, FRONT / "ranker_cv.json")
    print(f"\nwrote {OUT}")
    print(f"wrote {stamped}")
    if prev:
        print(
            f"old ({prev.get('model')}): frac80={fmt_ci(prev.get('frac_80'))} "
            f"ratio80={fmt_ci(prev.get('reruns_ratio_80'))}"
        )
    print(
        f"new ({r['selected']}): frac80={fmt_ci(out['old_vs_new']['new']['frac_80'])} "
        f"ratio80={fmt_ci(out['old_vs_new']['new']['reruns_ratio_80'])}"
    )
    if r.get("category_classifier") and not r["category_classifier"].get("skipped"):
        c = r["category_classifier"]
        tag = "EXPERIMENTAL" if c.get("experimental") else ""
        print(
            f"category classifier {tag}: acc={c['accuracy_mean']:.3f}±{c['accuracy_std']:.3f} "
            f"macro-F1={c['macro_f1_mean']:.3f}±{c['macro_f1_std']:.3f} n={c['n_flaky_labelled']}"
        )


if __name__ == "__main__":
    main()
