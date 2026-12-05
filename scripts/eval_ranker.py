"""Re-evaluate a saved ranker artifact and/or data/results/ranker_cv.json.

Prints the ablation table and writes data/results/ranker_eval.json (plus optional
frontend-friendly curves). Does not retrain.

Usage: python scripts/eval_ranker.py
"""
from __future__ import annotations

import json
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
    order = ["random", "heuristic", "hybrid_v1", "text", "code_ngrams", "lgbm_tuned", "xgb_tuned",
             "code_emb_lr", "codebert_lr", "fusion"]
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
            f"{name:>12}  frac80={fmt_ci(m['frac_80'])}  ratio80={fmt_ci(m['reruns_ratio_80'])}  "
            f"AP={fmt_ci(m['ap'])}  PR-AUC={fmt_ci(r['models'][name]['pooled_pr_auc'])}"
            + ("  ← selected" if name == r.get("selected") else "")
        )

    out = {
        "generated_at": r["generated_at"],
        "selected": r["selected"],
        "compute_seconds": r.get("compute_seconds"),
        "baseline_comparison": r.get("baseline_comparison"),
        "category_classifier": r.get("category_classifier"),
        "codebert": r.get("codebert"),
        "tuning": r.get("tuning"),
        "ablation": rows,
        "dataset": r.get("dataset"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    FRONT.mkdir(parents=True, exist_ok=True)
    (FRONT / "ranker_eval.json").write_text(json.dumps(out, indent=2))
    (FRONT / "ranker_cv.json").write_text(CV.read_text())
    print(f"\nwrote {OUT}")
    if r.get("category_classifier") and not r["category_classifier"].get("skipped"):
        c = r["category_classifier"]
        print(f"category classifier: acc={c['accuracy_mean']:.3f}±{c['accuracy_std']:.3f} "
              f"macro-F1={c['macro_f1_mean']:.3f}±{c['macro_f1_std']:.3f} n={c['n_flaky_labelled']}")


if __name__ == "__main__":
    main()
