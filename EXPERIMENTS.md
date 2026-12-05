# Experiments

Every number below is produced by a script in this repository. Re-run the chain to regenerate it.

```bash
python scripts/download_datasets.py          # data/raw/ + MANIFEST.json
python scripts/build_idoft_dataset.py        # data/processed/idoft_*.csv*
python scripts/train_ranker.py               # data/results/ranker_cv.json + jitter/assets/ranker.joblib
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
| Features per test | 37 static + token string |

By language (matched flaky / discovered): Python 1,226 / 28,618 · Java 2,596 / 224,773.

Provenance digests: `data/raw/MANIFEST.json`. Per-project match status: `data/processed/idoft_projects.csv`.

## Ranking model (grouped CV)

Script: `scripts/train_ranker.py`. Splitter: `StratifiedGroupKFold(groups=project, n_splits=5)`. Models compared: uniform random, static-smell heuristic, LightGBM on the 37 features, TF-IDF + logistic regression on tokens, and a per-project rank blend (`hybrid`).

**Headline metric:** within each held-out project that has ≥1 known flaky test, the fraction of the suite that must be inspected in ranked order to reach 50% / 80% of that project's known flaky tests, versus the exact expectation for a random order. 95% CIs are bootstrap percentiles over projects (2,000 resamples).

### All languages (423 projects with ≥1 known flaky)

| Model | Mean frac to 50% | Mean frac to 80% | Total-reruns ratio vs random @80% (95% CI) | Per-project AP |
|---|---|---|---|---|
| Random | 0.468 | 0.668 | 0.980 [0.912, 1.047] | 0.171 |
| Smell heuristic | 0.395 | 0.546 | 0.724 [0.603, 0.838] | 0.230 |
| LightGBM | 0.401 | 0.529 | 0.759 | 0.229 |
| TF-IDF + LR | 0.406 | 0.569 | 0.828 | 0.208 |
| **Hybrid (selected)** | **0.380** [0.356, 0.404] | **0.525** [0.498, 0.553] | **0.747 [0.662, 0.827]** | **0.224** [0.198, 0.250] |

Reading the headline: across projects, the hybrid order needs about **75% of the reruns a random order would need** to surface 80% of known flaky tests (bootstrap CI 66–83%).

### By language (hybrid)

| Language | Projects | Frac to 80% (mean) | Random frac to 80% | Reruns ratio @80% |
|---|---|---|---|---|
| Python | 283 | 0.541 | 0.658 | 0.707 [0.636, 0.786] |
| Java | 140 | 0.517 | 0.674 | 0.751 [0.660, 0.845] |

Pooled fold PR-AUC stays near prevalence (hybrid ≈ 0.021, prevalence ≈ 0.015). That is expected for this positive-unlabelled, cross-project setting and is **not** the headline — prioritisation within a project is.

Artifact used by `jitter scan` by default: `jitter/assets/ranker.joblib` (trained on all IDoFT projects). End-to-end scans in `results/scans/` use `data/models/ranker_e2e_holdout.joblib`, trained with those scan targets held out, so their prioritisation numbers are out-of-sample.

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

- Cross-project PR-AUC remains near prevalence; do not cite it as a detection score.
- `marine-api` ran clean under our seed budget — IDoFT still lists 12 known flakes there.
- Gradle method-level ordering is not validated end-to-end.
- Loopback `netem` stress needs the `sch_netem` kernel module.
- CodeBERT / UniXcoder fusion was not run in this revision.
