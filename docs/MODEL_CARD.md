# Model card — Jitter flaky-test risk ranker

## Model details
- **Name:** `xgb_rich` (XGBoost + richer static/source features + within-project relative ranks)
- **Selected by:** lowest mean fraction of suite to reach 80% of known flaky tests under project-grouped CV (tie-break: `reruns_ratio_80`)
- **Training data:** IDoFT `py-data.csv` + `pr-data.csv` (Java `ID` / NonDex excluded); 253,391 tests / 3,822 known flaky / 459 projects
- **Task:** rank tests within a project by flakiness risk so active reruns find flakes earlier
- **Features:** 52 static/source signals + 51 within-project relative ranks (`r_*`). Ablation also evaluates char-TF-IDF TruncatedSVD (64-d) code embeddings and a calibrated XGB+text+SVD stack — neither won the headline metric
- **Hyperparameters:** Optuna (8 trials, warm-started from PR #4 winners) on a 60k stratified subsample; outer metrics on full data, seed=0
- **Intended use:** `jitter scan` prioritisation only — confirmation still comes from executing the suite
- **Artifact:** `jitter/assets/ranker.joblib`. Holdout for e2e scan targets: `data/models/ranker_e2e_holdout.joblib`

## Metrics (project-grouped StratifiedGroupKFold, 5 folds)
Source: `data/results/ranker_cv.json` / `ranker_eval.json` / `ranker_eval_2026-12-05T195754.289018+0000.json`.

### Old vs new

| | Frac suite @80% | Reruns vs random @80% | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Previous (`xgb_tuned`, PR #4) | 0.500 [0.473, 0.527] | 0.693 [0.601, 0.781] | 0.080 | 0.789 |
| **Shipped (`xgb_rich`)** | **0.498 [0.470, 0.526]** | **0.660 [0.557, 0.765]** | **0.079** | **0.787** |

Train + CV wall clock: **1203 s**.

### Category classifier — experimental
Merged rare classes; rich static + fold-fit SVD-32; accuracy **0.618 ± 0.071**, macro-F1 **0.247 ± 0.035**. Still weak — active evidence is the cause of record.

## Limitations
- Positive-unlabelled: tests absent from IDoFT are “not known flaky”, not proven stable
- Cross-project PR-AUC is secondary; the headline is *within-project* ranking
- Stack / SVD arms lose on frac@80% and are not the default scorer
- Does not replace active detection

## Reproduce
```bash
python scripts/download_datasets.py
python scripts/build_idoft_dataset.py
python scripts/enrich_idoft_sources.py
python scripts/train_ranker.py --optuna-trials 8
python scripts/eval_ranker.py
```

Generated: 2026-12-05T19:57:54.289018+00:00
