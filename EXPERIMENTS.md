# Experiments

Every number below is produced by a script in this repository. Re-run the chain to regenerate it.

```bash
python scripts/download_datasets.py          # data/raw/ + MANIFEST.json
python scripts/build_idoft_dataset.py        # data/processed/idoft_*.csv*
python scripts/enrich_idoft_sources.py       # optional: test source for n-grams / CodeBERT
python scripts/embed_code.py --sample 8000 --model microsoft/codebert-base   # optional CodeBERT probe
python scripts/train_ranker.py --optuna-trials 16
python scripts/eval_ranker.py                # data/results/ranker_eval.json
python scripts/eval_codebert_probe.py        # optional sample probe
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
| Features per test | 37 static (+ 36 within-project relative ranks) + tokens + source |

By language (matched flaky / discovered): Python 1,226 / 28,618 · Java 2,596 / 224,773.

Provenance digests: `data/raw/MANIFEST.json`. Per-project match status: `data/processed/idoft_projects.csv`.

## Ranking model upgrade (grouped CV)

Scripts: `scripts/train_ranker.py`, `scripts/eval_ranker.py`. Splitter: `StratifiedGroupKFold(groups=project, n_splits=5)`. Optuna tunes LightGBM and XGBoost on a 60k stratified subsample (16 trials, inner 3-fold grouped CV), then outer evaluation is on the full table. Selection criterion: lowest mean `frac_80`, then `reruns_ratio_80`.

**Headline metric:** within each held-out project that has ≥1 known flaky test, the fraction of the suite that must be inspected in ranked order to reach 80% of that project's known flaky tests, versus the exact expectation for a random order. 95% CIs are bootstrap percentiles over projects (2,000 resamples). Source JSON: `data/results/ranker_cv.json` / `ranker_eval.json`.

### Ablation (423 projects with ≥1 known flaky)

| Model | Frac suite @80% (95% CI) | Reruns vs random @80% | Per-project AP | Pooled PR-AUC | Pooled ROC-AUC |
|---|---|---|---|---|---|
| Random | 0.668 [0.643, 0.690] | 0.980 [0.910, 1.043] | 0.171 | 0.015 | 0.500 |
| Smell heuristic | 0.544 [0.515, 0.570] | 0.732 [0.605, 0.876] | 0.224 | 0.021 | 0.593 |
| Previous hybrid (`hybrid_v1`) | 0.527 [0.500, 0.553] | 0.747 [0.662, 0.833] | 0.221 | 0.021 | 0.554 |
| TF-IDF + LR | 0.569 [0.542, 0.595] | 0.828 [0.722, 0.933] | 0.208 | 0.022 | 0.593 |
| Code char-ngrams (3–5) + LR | 0.550 [0.522, 0.577] | 0.807 [0.690, 0.919] | 0.226 | 0.030 | 0.631 |
| LightGBM tuned + relative feats | 0.516 [0.488, 0.545] | 0.738 [0.627, 0.841] | 0.225 | 0.080 | 0.754 |
| Fusion (LGBM+text+ngrams) | 0.505 [0.478, 0.534] | 0.722 [0.609, 0.830] | 0.229 | 0.022 | 0.575 |
| **XGBoost tuned + relative feats (selected)** | **0.500 [0.473, 0.527]** | **0.693 [0.601, 0.781]** | **0.244** | **0.080** | **0.789** |

Versus the previously shipped hybrid (0.747× / 52.5% suite): tuned XGBoost reaches **0.693×** random reruns and **50.0%** of the suite to find 80% of known flaky tests. Compute for this train run: **933s** on a 4-vCPU CPU host.

### By language (`xgb_tuned`)

| Language | Projects | Frac to 80% | Random frac to 80% | Reruns ratio @80% (95% CI) |
|---|---|---|---|---|
| Python | 283 | 0.522 | 0.658 | 0.737 [0.642, 0.835] |
| Java | 140 | 0.449 | 0.674 | 0.689 [0.594, 0.784] |

### Root-cause classifier (static → coarse IDoFT category)

Grouped CV on the 3,821 flaky tests that carry an IDoFT category. Predicts `{order-dependent, non-deterministic, non-idempotent, timing, unordered, other}` from static features only.

| Metric | Value |
|---|---|
| Accuracy | 0.611 ± 0.060 |
| Macro-F1 | 0.162 ± 0.032 |

Macro-F1 is weak (classes are heavily skewed toward order-dependent). Active evidence in `jitter scan` remains the primary cause labeler; this classifier is an ablation on static cues alone.

### CodeBERT / neural embeddings

Full CodeBERT over 253k tests is not CPU-feasible here (~4 seq/s ≈ 18h). We ship:

1. **Code char-ngrams** as the full-data code representation (table above). They did **not** beat tuned XGBoost on frac@80% / reruns ratio.
2. **Flakify-style frozen CodeBERT probe** (`scripts/embed_code.py --model microsoft/codebert-base --sample 8000` → `scripts/eval_codebert_probe.py`):

| | Mean PR-AUC | Mean ROC-AUC |
|---|---|---|
| Frozen CodeBERT + LR (8k stratified sample, grouped CV) | 0.615 | 0.651 |
| Smell heuristic on the same rows | 0.558 | 0.595 |
| Sample prevalence (balanced by construction) | 0.478 | — |

Source: `data/results/codebert_probe.json`. This probe is **not** the headline suite-ranking metric; embeddings help vs heuristic on the sample, but the full-data ranking winner remains **xgb_tuned**.

Artifact used by `jitter scan`: `jitter/assets/ranker.joblib` (**xgb_tuned**). Holdout for e2e targets: `data/models/ranker_e2e_holdout.joblib`. Model card: `docs/MODEL_CARD.md`.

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

- Cross-project PR-AUC (0.080 for xgb_tuned) is better than prevalence (0.015) but still not a detection score — cite within-project frac/reruns.
- Coarse category classifier macro-F1 (0.16) is weak; active evidence remains the cause of record.
- Full-corpus CodeBERT ranking was not CPU-feasible; sample probe helps vs heuristic but did not displace xgb_tuned.
- `marine-api` ran clean under our seed budget — IDoFT still lists 12 known flakes there.
- Gradle method-level ordering is not validated end-to-end.
- Loopback `netem` stress needs the `sch_netem` kernel module.
