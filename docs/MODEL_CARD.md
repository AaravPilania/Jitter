# Model card — Jitter flaky-test risk ranker

## Model details
- **Name:** `xgb_tuned` (XGBoost + within-project relative static features)
- **Selected by:** lowest mean fraction of suite to reach 80% of known flaky tests under project-grouped CV (tie-break: `reruns_ratio_80`)
- **Training data:** IDoFT `py-data.csv` + `pr-data.csv` (Java `ID` / NonDex rows excluded); 253,391 tests / 3,822 known flaky / 459 projects
- **Task:** rank tests within a project by flakiness risk so active reruns find flakes earlier
- **Features:** 37 static smells/structure + 36 within-project relative ranks (`r_*`); optional TF-IDF / char-ngram arms in the ablation only
- **Hyperparameters:** Optuna (16 trials) on a 60k stratified subsample with inner 3-fold grouped CV; outer metrics on full data
- **Intended use:** `jitter scan` prioritisation only — confirmation still comes from executing the suite
- **Artifact:** `jitter/assets/ranker.joblib` (~60 KB). Holdout for e2e scan targets: `data/models/ranker_e2e_holdout.joblib`

## Metrics (project-grouped StratifiedGroupKFold, 5 folds)
Source: `data/results/ranker_cv.json` / `ranker_eval.json` (bootstrap 2,000 over projects).

| | Frac suite @80% | Reruns vs random @80% | Per-project AP | Pooled PR-AUC | Pooled ROC-AUC |
|---|---|---|---|---|---|
| Random | 0.668 [0.643, 0.690] | 0.980 [0.910, 1.043] | 0.171 | 0.015 | 0.500 |
| Smell heuristic | 0.544 [0.515, 0.570] | 0.732 [0.605, 0.876] | 0.224 | 0.021 | 0.593 |
| Previous hybrid | 0.527 [0.500, 0.553] | 0.747 [0.662, 0.833] | 0.221 | 0.021 | 0.554 |
| Code char-ngrams + LR | 0.550 [0.522, 0.577] | 0.807 [0.690, 0.919] | 0.226 | 0.030 | 0.631 |
| LightGBM tuned | 0.516 [0.488, 0.545] | 0.738 [0.627, 0.841] | 0.225 | 0.080 | 0.754 |
| Fusion blend | 0.505 [0.478, 0.534] | 0.722 [0.609, 0.830] | 0.229 | 0.022 | 0.575 |
| **XGBoost tuned (shipped)** | **0.500 [0.473, 0.527]** | **0.693 [0.601, 0.781]** | **0.244** | **0.080** | **0.789** |

Train + CV wall clock for this run: **933 s** (4-vCPU CPU host).

### Coarse root-cause classifier (static features → IDoFT category)
Grouped CV on 3,821 labelled flaky tests: accuracy **0.611 ± 0.060**, macro-F1 **0.162 ± 0.032**. Classes are dominated by order-dependent; active evidence in `jitter scan` remains the cause of record.

### Neural code embeddings
Full CodeBERT over 253k tests is not practical on CPU here. Char-ngrams cover the full table; optional sample probe via `scripts/embed_code.py --sample 8000` + `scripts/eval_codebert_probe.py`. The n-gram and fusion arms did **not** beat tuned XGBoost on the headline metric, so they are not shipped as the default scorer.

## Limitations
- Positive-unlabelled: tests absent from IDoFT are “not known flaky”, not proven stable
- Cross-project PR-AUC stays modest; the headline is *within-project* ranking
- Does not replace active detection

## Reproduce
```bash
python scripts/download_datasets.py
python scripts/build_idoft_dataset.py
python scripts/enrich_idoft_sources.py   # optional, for n-grams / CodeBERT
python scripts/train_ranker.py --optuna-trials 16
python scripts/eval_ranker.py
```

Generated: 2026-12-05T18:14:56.837263+00:00
