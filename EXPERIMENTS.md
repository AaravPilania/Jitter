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

- Cross-project PR-AUC (~0.08) is better than prevalence (~0.015) but still not a detection score — cite within-project frac/reruns.
- Category classifier remains **experimental** (macro-F1 0.25); active evidence is the cause of record.
- Calibrated stack / code-SVD did not beat `xgb_rich` on the headline metric.
- Full-corpus CodeBERT ranking was not CPU-feasible.
- `marine-api` ran clean under our seed budget — IDoFT still lists 12 known flakes there.
- Gradle method-level ordering is not validated end-to-end.
- Loopback `netem` stress needs the `sch_netem` kernel module.
