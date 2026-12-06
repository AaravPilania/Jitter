# Experiments

Every number below is produced by a script in this repository. Re-run the chain to regenerate it.

```bash
python scripts/download_datasets.py          # data/raw/ + MANIFEST.json
python scripts/build_idoft_dataset.py        # data/processed/idoft_*.csv*
python scripts/enrich_idoft_sources.py       # test source for SVD / n-grams
python scripts/train_ranker.py --optuna-trials 8
python scripts/eval_ranker.py                # data/results/ranker_eval.json (+ timestamped copy)
python scripts/run_idoft_e2e.py              # results/scans/*.json
python scripts/export_frontend_data.py       # frontend/public/data/*
```

## Dataset (IDoFT)

Source: [TestingResearchIllinois/idoft](https://github.com/TestingResearchIllinois/idoft) `py-data.csv` + `pr-data.csv` (Java `ID` / NonDex rows excluded). Test source is fetched at the labelled SHA with a sparse blob-filtered checkout.

| | |
|---|---|
| Projects attempted | 503 |
| Projects with extractable tests (`ok`) | 459 |
| Fetch failed / no tests | 35 / 9 |
| Tests discovered | 253,391 |
| IDoFT labels matched to source | 3,817 / 4,354 (87.7%) |
| Matched flaky tests in the training table | 3,822 |
| Features per test | 52 static/source (+ 51 within-project relative ranks) + tokens + source |

By language (matched flaky / discovered): Python 1,226 / 28,618 · Java 2,596 / 224,773.

Provenance digests: `data/raw/MANIFEST.json`. Per-project match status: `data/processed/idoft_projects.csv`.

## Ranking model v2 (grouped CV)

Scripts: `scripts/train_ranker.py`, `scripts/eval_ranker.py`. Splitter: `StratifiedGroupKFold(groups=project, n_splits=5, seed=0)` — same protocol as PR #4. Optuna (8 trials, warm-started from prior winners) on a 60k stratified subsample. Selection: lowest mean `frac_80`, then `reruns_ratio_80`.

**Headline metric:** within each held-out project with ≥1 known flaky test, fraction of the suite inspected to reach 80% of known flaky tests vs random expectation. 95% CIs = bootstrap over projects (2,000). Sources: `data/results/ranker_cv.json`, `ranker_eval.json`, timestamped `ranker_eval_2026-12-05T195754.289018+0000.json`.

### Old vs new

| | Frac suite @80% | Reruns vs random @80% | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Previous selected (`xgb_tuned`, PR #4 committed) | 0.500 [0.473, 0.527] | 0.693 [0.601, 0.781] | 0.080 | 0.789 |
| **New selected (`xgb_rich`)** | **0.498 [0.470, 0.526]** | **0.660 [0.557, 0.765]** | **0.079** | **0.787** |

### Ablation (this run, 423 projects)

| Model | Frac suite @80% (95% CI) | Reruns vs random @80% | Per-project AP | Pooled PR-AUC | Pooled ROC-AUC |
|---|---|---|---|---|---|
| Random | 0.668 [0.643, 0.690] | 0.980 [0.910, 1.043] | 0.171 | 0.015 | — |
| Smell heuristic | 0.549 [0.520, 0.578] | 0.738 [0.613, 0.867] | 0.221 | 0.021 | 0.593 |
| Previous hybrid (`hybrid_v1`) | 0.524 [0.496, 0.550] | 0.747 [0.661, 0.833] | 0.227 | 0.021 | 0.554 |
| TF-IDF + LR | 0.569 [0.543, 0.596] | 0.828 [0.730, 0.940] | 0.208 | 0.022 | 0.593 |
| Code SVD (char TF-IDF → 64-d) + LR | 0.584 [0.556, 0.612] | 0.847 [0.749, 0.938] | 0.207 | 0.025 | 0.597 |
| XGBoost v1 feats (`xgb_tuned`) | 0.504 [0.475, 0.532] | 0.683 [0.587, 0.776] | 0.243 | 0.078 | 0.785 |
| LightGBM rich | 0.508 [0.480, 0.535] | 0.725 [0.621, 0.811] | 0.232 | 0.080 | 0.759 |
| Calibrated stack (XGB+text+SVD) | 0.508 [0.479, 0.536] | 0.661 [0.543, 0.768] | 0.233 | 0.022 | 0.585 |
| **XGBoost rich (selected)** | **0.498 [0.470, 0.526]** | **0.660 [0.557, 0.765]** | **0.232** | **0.079** | **0.787** |

Stack and code-SVD did **not** win the headline metric; shipped artifact is **`xgb_rich`**. Train+CV wall: **1203s**.

### By language (`xgb_rich`)

| Language | Projects | Frac to 80% | Random frac to 80% | Reruns ratio @80% (95% CI) |
|---|---|---|---|---|
| Python | 283 | 0.518 | 0.658 | 0.713 [0.609, 0.818] |
| Java | 140 | 0.460 | 0.674 | 0.655 [0.538, 0.761] |

### Category classifier (experimental)

Grouped CV on 3,821 labelled flaky tests. Rare classes merged (`timing`+`unordered`+`other` → `other`); features = rich static + fold-fit code SVD (32-d); `class_weight=balanced`.

| Metric | Value |
|---|---|
| Accuracy | 0.618 ± 0.071 |
| Macro-F1 | 0.247 ± 0.035 |

Still **weak** (order-dependent dominates). Marked `experimental` in JSON; active flip evidence remains the cause of record. Do not cite as a product metric.

### Code embeddings

Lean full-data path is **TruncatedSVD** of char TF-IDF (64-d), fit inside each CV fold (no leakage). Full CodeBERT over 253k tests remains CPU-infeasible; the earlier 8k CodeBERT probe stays in `codebert_probe.json` as a secondary note only.

Artifact used by `jitter scan`: `jitter/assets/ranker.joblib` (**xgb_rich**). Holdout: `data/models/ranker_e2e_holdout.joblib`. Model card: `docs/MODEL_CARD.md`.

## Dual-seed verification + extended sweeps

Script: `scripts/sweep_and_verify.py`. Sources: `data/results/dual_seed_eval.json`, `dual_seed_eval_2026-12-05T203018.870842+0000.json`, `sweep_log.json`.

### Optuna until plateau
Each family (`xgb_clf`, `xgb_ltr` with `rank:pairwise` / `rank:ndcg`): rounds of 12 trials on a 60k subsample (inner 3-fold grouped PR-AUC), then full-table 3-fold `frac_80`. Stop after **2 consecutive rounds** without improvement beyond CI noise.

| Family | Trials | Plateau round | Best full-table frac@80% | Best ratio@80% |
|---|---|---|---|---|
| XGB classifier | 36 | 3 | 0.498 [0.471, 0.528] | 0.700 |
| XGBRanker (LTR) | 36 | 3 | 0.552 [0.526, 0.578] | 0.779 |

LTR plateaued **worse** than the classifier on the headline metric. Classifier sweep did not clearly beat the shipped `xgb_rich` under the dual-seed keep rule.

### Dual-seed 5-fold verify (seeds 0 and 1)

| Model | Seed 0 frac@80% / ratio@80% | Seed 1 frac@80% / ratio@80% | Keep? |
|---|---|---|---|
| **xgb_rich (baseline)** | 0.504 [0.477, 0.531] / 0.704 [0.601, 0.795] | 0.500 [0.473, 0.528] / 0.680 [0.574, 0.781] | shipped |
| xgb_clf_swept | 0.494 / 0.676 | 0.489 / 0.673 | no — point-better but CIs overlap; not clear |
| xgb_ltr | 0.540 / 0.770 | 0.547 / 0.784 | no — worse |
| xgb_ltr_prior | 0.547 / 0.770 | 0.553 / 0.757 | no — worse |

Seeds **agree** for `xgb_rich` (overlapping CIs; Δfrac≈0.003). No challenger kept. Sweep+verify wall: **1231s**.

### Held-out e2e scan
`jitter scan` freezegun @ `b46da782…` with `data/models/ranker_e2e_holdout.joblib` (freezegun excluded from training): known-flaky reach@80% = **67 ranked vs 87.2 random** (ratio 0.77); reach@50% = 22 vs 50.9. JSON: `data/results/e2e_holdout_freezegun.json`, report `results/scans/freezegun_holdout_v2.json`.

## Held-out generalisation + budget curves

Script: `scripts/eval_generalisation.py --seeds 0,1` → `data/results/generalisation.json`, `docs/figures/budget_curve_cv.png`, `docs/figures/budget_curve_transfer.png`. Model: `xgb_rich` hyperparameters (`BASELINE_CLF`), refit on each training split. Each split asserts that no project is in both train and test. CIs: bootstrap over projects (2,000). Paired deltas resample projects jointly for both rankers. Wall time for both seeds: about 6 min on 8 cores.

Run note: `idoft_sources.csv.gz` is a regenerable intermediate that isn't committed, and it wasn't present for this run, so source-derived extras fell back to the token column (`sweep_and_verify.load_frame`). The grouped-CV row still reproduces the committed headline: 0.497 [0.470, 0.526] here vs 0.498 [0.470, 0.526] in `ranker_eval.json`.

| Protocol | Seed | Ranker | Frac @80% | Tests vs random @80% | Projects |
|---|---|---|---|---|---|
| Grouped 5-fold CV | 0 | xgb_rich | 0.497 [0.470, 0.526] | 0.692 [0.573, 0.798] | 423 |
| | 0 | heuristic | 0.550 [0.523, 0.578] | 0.712 [0.599, 0.819] | 423 |
| | 0 | longest first | 0.551 [0.524, 0.579] | 0.808 [0.718, 0.899] | 423 |
| | 0 | random (sampled) | 0.650 [0.626, 0.674] | 1.039 [0.977, 1.103] | 423 |
| | 1 | xgb_rich | 0.497 [0.470, 0.526] | 0.704 [0.601, 0.808] | 423 |
| | 1 | heuristic | 0.550 [0.522, 0.579] | 0.725 [0.619, 0.834] | 423 |
| Java → Python | 0 | xgb_rich | 0.547 [0.510, 0.583] | 0.766 [0.671, 0.873] | 283 |
| | 0 | heuristic | 0.562 [0.526, 0.594] | 0.824 [0.738, 0.920] | 283 |
| | 1 | xgb_rich | 0.543 [0.509, 0.580] | 0.759 [0.661, 0.859] | 283 |
| | 1 | heuristic | 0.584 [0.548, 0.618] | 0.858 [0.765, 0.959] | 283 |
| Python → Java | 0 | xgb_rich | 0.460 [0.414, 0.507] | 0.660 [0.570, 0.762] | 140 |
| | 0 | heuristic | 0.511 [0.460, 0.560] | 0.719 [0.589, 0.865] | 140 |
| | 1 | xgb_rich | 0.460 [0.416, 0.507] | 0.707 [0.603, 0.815] | 140 |
| | 1 | heuristic | 0.499 [0.451, 0.548] | 0.691 [0.568, 0.805] | 140 |

Paired, xgb_rich minus baseline, frac@80% (negative = fewer tests). The second number in each cell is the paired size-weighted tests ratio.

| Protocol | Seed | vs heuristic | vs longest first | vs random |
|---|---|---|---|---|
| Grouped CV | 0 | −0.053 [−0.083, −0.023] · 0.972 [0.823, 1.133] | −0.054 [−0.079, −0.027] · 0.856 [0.722, 0.984] | −0.153 [−0.186, −0.116] · 0.666 [0.540, 0.803] |
| Grouped CV | 1 | −0.053 [−0.083, −0.023] · 0.972 [0.825, 1.124] | −0.053 [−0.079, −0.027] · 0.869 [0.739, 1.001] | −0.167 [−0.204, −0.133] · 0.693 [0.573, 0.800] |
| Java → Python | 0 | −0.015 [−0.050, +0.021] · 0.929 [0.846, 1.016] | −0.020 [−0.054, +0.012] · 0.969 [0.874, 1.070] | −0.116 [−0.156, −0.069] · 0.756 [0.649, 0.880] |
| Java → Python | 1 | −0.041 [−0.076, −0.005] · 0.885 [0.808, 0.963] | −0.029 [−0.060, +0.003] · 0.947 [0.856, 1.043] | −0.127 [−0.169, −0.084] · 0.810 [0.689, 0.942] |
| Python → Java | 0 | −0.051 [−0.100, +0.000] · 0.918 [0.795, 1.074] | −0.056 [−0.101, −0.011] · 0.808 [0.718, 0.920] | −0.217 [−0.271, −0.162] · 0.625 [0.523, 0.732] |
| Python → Java | 1 | −0.039 [−0.093, +0.014] · 1.024 [0.871, 1.218] | −0.058 [−0.103, −0.014] · 0.870 [0.735, 1.007] | −0.207 [−0.269, −0.146] · 0.717 [0.597, 0.842] |

What this shows:
- The ranker beats random order in every protocol and seed, with CIs well clear of zero.
- Within the training protocol, it beats the smell heuristic per project (−5.3 points). It does **not** clearly beat the heuristic on the size-weighted tests ratio, so on the largest suites the heuristic is competitive.
- After cross-language transfer, the margin over the heuristic shrinks and is CI-clear in only 1 of 4 cases.
- History baselines (recency, most-failed) can't be computed because IDoFT has no CI history.

## Active detection on real IDoFT projects

Script: `scripts/run_idoft_e2e.py`. Each row is one `jitter scan <url> --rev <sha> --known idoft` run. Confirmed = observed pass/fail flip under shuffle / reverse / replay / stress / isolation / repeat-in-session.

| Project | Lang | SHA | Mode | Known (IDoFT) | Confirmed | Overlap | New | Causes | Wall |
|---|---|---|---|---|---|---|---|---|---|
| freezegun | py | `b46da782a7a0` | active | 14 | 13 | 12 | 1 | OD 13 | 27s |
| crom | py | `98bb6be4e32b` | active | 38 | 19 | 16 | 3 | OD 15, NIO 4 | 12s |
| pykicad | py | `cdebcaeb4ab6` | active | 28 | 28 | 28 | 0 | OD 28 | 47s |
| http-request | java | `2d62a3e9da72` | active | 28 | 28 | 28 | 0 | OD 28 | 47s |
| json-iterator | java | `6925cf4c19d3` | active | 27 | 20 | 18 | 2 | OD 19, NIO 1 | 24s |
| visualee | java | `88732d9dbe50` | active | 47 | 47 | 47 | 0 | OD 47 | 25s |
| ormlite-core | java | `632b87c2a455` | active | 87 | 57 | 57 | 0 | OD 57 | 38s |
| marine-api | java | `af0003847db9` | active | 12 | 0 | 0 | 0 | — | 23s |

Totals over the eight active scans: **212 confirmed flaky tests**, 206 also listed in IDoFT, 6 not listed there, **28,218 test executions**, 279s wall on this host.

Cause totals: order-dependent 207, non-idempotent 5. (Network stress was skipped on this host — `tc netem` / `sch_netem` unavailable.)

Raw reports: `results/scans/<name>.json`. Index used by the UI: `frontend/public/data/index.json`.

### Prioritisation on those same scans (known flaky)

Ranked tests to reach 50% / 100% of IDoFT-known flaky tests vs random expectation (from each report's `prioritisation.known_flaky`):

| Project | Ranked @50% | Random @50% | Ranked @100% | Random @100% |
|---|---|---|---|---|
| freezegun | 47 | 50.9 | 97 | 101.7 |
| crom | 37 | 41.4 | 81 | 82.8 |
| pykicad | 21 | 23.7 | 48 | 47.3 |
| http-request | 108 | 79.2 | 139 | 158.3 |
| json-iterator | 135 | 167.1 | 341 | 334.1 |
| visualee | 44 | 60.5 | 116 | 118.5 |
| ormlite-core | 721 | 544.5 | 1021 | 1076.6 |
| marine-api | 117 | 427.8 | 199 | 855.7 |

Single-project ranks are noisy; the CV table above is the honest aggregate.

## Fixture ground truth

```bash
python -m jitter scan tests/fixture_projects/py_flaky --current-env --runs 6 --reruns 4 --stress cpu
```

Confirms three planted flakes with the right causes: `test_a_victim` (OD-victim), `test_coin_flip` (randomness / NOD), `test_not_idempotent` (NIO). The stable arithmetic test and the polluter are not flagged.

## What is still weak / missing

- No evaluation yet against a second labelled corpus (for example FlakeFlagger's rerun-based labels) or against CI-history baselines.
- Against the smell heuristic, the size-weighted gain is not significant, and after cross-language transfer the gain is small.
- Cross-project PR-AUC (~0.08) is better than prevalence (~0.015) but still not a detection score — cite within-project frac/reruns.
- Category classifier remains **experimental** (macro-F1 0.25); active evidence is the cause of record.
- Calibrated stack / code-SVD did not beat `xgb_rich` on the headline metric.
- Full-corpus CodeBERT ranking was not CPU-feasible.
- `marine-api` ran clean under our seed budget — IDoFT still lists 12 known flakes there.
- Gradle method-level ordering is not validated end-to-end.
- Loopback `netem` stress needs the `sch_netem` kernel module.
