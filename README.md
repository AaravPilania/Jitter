# Jitter

**Hybrid flaky-test detector.** Rank a suite by flakiness risk, then actually rerun it out of order (and under stress) until tests flip. Confirmed flips are ground truth; the model only decides which tests to burn budget on first.

```bash
pip install -e .
jitter scan https://github.com/spulec/freezegun --rev b46da782a7a051081fd51577749cfc0074db0cc6 --known idoft
```

![Landing](docs/screenshots/landing.png)
![Dashboard](docs/screenshots/dashboard.png)

## What it does

1. **Discover + rank** — richer static/source features + within-project relative ranks, scored by Optuna-tuned XGBoost on IDoFT (ablation vs v1 XGB / calibrated stack / code-SVD in `EXPERIMENTS.md`).
2. **Active detection** — reverse order, seeded shuffles, replay of failing orders, CPU stress, isolation, and (Python / JUnit 4) in-session re-execution. Auto-detects pytest, Maven, or Gradle.
3. **Classify** — order-dependent, non-idempotent, timing, concurrency, network, randomness, from the evidence of *which* perturbation flipped the test. The static category head is **experimental** and weak.

Static-only mode is labelled as such when a suite cannot be executed.

## Results at a glance

![Budget curve, project-grouped CV](docs/figures/budget_curve_cv.png)

Every curve is out-of-fold: the projects being scored were never in training. One command regenerates the
curves, the tables below, and `data/results/generalisation.json` (about 6 min on 8 CPU cores):

```bash
python scripts/eval_generalisation.py --seeds 0,1
```

**Same 423 held-out projects, seed 0** (seed 1 agrees, both in the JSON). Frac@80% = share of each suite run, in ranked order, before 80% of its known flaky tests have run (mean over projects, 95% bootstrap CI over projects). Tests ratio = total tests run to reach 80%, summed over projects, divided by random order's.

| Ranker | Frac suite @80% | Tests vs random @80% |
|---|---|---|
| Random order (sampled) | 0.650 [0.626, 0.674] | 1.039 [0.977, 1.103] |
| Longest test first | 0.551 [0.524, 0.579] | 0.808 [0.718, 0.899] |
| Smell heuristic | 0.550 [0.523, 0.578] | 0.712 [0.599, 0.819] |
| **Jitter `xgb_rich`** | **0.497 [0.470, 0.526]** | **0.692 [0.573, 0.798]** |

Paired by project, `xgb_rich` minus the smell heuristic is **−0.053 [−0.083, −0.023]** on frac@80% (both seeds). On the size-weighted tests ratio the gap over the heuristic is **not** significant (0.972 [0.823, 1.133]): on the largest suites a good smell heuristic is about as useful. Recency or most-failed baselines are not shown because IDoFT has no CI run history, so they can't be computed honestly here.

**Cross-language transfer.** The model was trained on one language only and scored on every project of the other (no project overlap):

![Budget curve, cross-language transfer](docs/figures/budget_curve_transfer.png)

| Split (seed 0) | Held-out projects | `xgb_rich` frac@80% | Random | Paired Δ vs heuristic | Paired Δ vs random |
|---|---|---|---|---|---|
| Train Java → test Python | 283 | 0.547 [0.510, 0.583] | 0.662 | −0.015 [−0.050, +0.021] | −0.116 [−0.156, −0.069] |
| Train Python → test Java | 140 | 0.460 [0.414, 0.507] | 0.678 | −0.051 [−0.100, +0.000] | −0.217 [−0.271, −0.162] |

Honest read: the ranker transfers across languages and clearly beats random order in both directions (both seeds). Its edge over the hand-written smell heuristic after transfer is small and only CI-clear in one of four seed × direction cases (seed 1 Java → Python: −0.041 [−0.076, −0.005]).

## Honest headline numbers (training protocol)

Produced by `scripts/train_ranker.py` / `scripts/eval_ranker.py`. Full tables: [`EXPERIMENTS.md`](EXPERIMENTS.md). Timestamped eval: `data/results/ranker_eval_2026-12-05T195754.289018+0000.json`.

**Old vs new (same project-grouped CV protocol, bootstrap CIs over projects):**

| | Frac suite @80% | Reruns vs random @80% | Pooled PR-AUC | Pooled ROC-AUC |
|---|---|---|---|---|
| Previous selected (`xgb_tuned`, PR #4) | 0.500 [0.473, 0.527] | 0.693 [0.601, 0.781] | 0.080 | 0.789 |
| **New selected (`xgb_rich`)** | **0.498 [0.470, 0.526]** | **0.660 [0.557, 0.765]** | **0.079** | **0.787** |

Honest read: richer features give a modest gain on the headline reruns ratio (0.693→0.660). Calibrated stack and code-SVD alone did **not** beat `xgb_rich` on frac@80%, so they are not shipped as the default scorer.

**Dual-seed verification** (`scripts/sweep_and_verify.py` → `data/results/dual_seed_eval.json`): Optuna clf + `rank:pairwise`/`rank:ndcg` sweeps until frac@80% plateaued (2 stagnant rounds). Then 5-fold grouped CV at seeds **0 and 1**:

| Seed | `xgb_rich` frac@80% | `xgb_rich` ratio@80% |
|---|---|---|
| 0 | 0.504 [0.477, 0.531] | 0.704 [0.601, 0.795] |
| 1 | 0.500 [0.473, 0.528] | 0.680 [0.574, 0.781] |

Seeds agree (overlapping CIs; Δfrac≈0.003). Extended sweeps / LTR / train-only priors did **not** beat `xgb_rich` on both seeds with clear CI evidence — artifact unchanged. A single held-out `jitter scan` on freezegun (14 known flaky) is in `EXPERIMENTS.md`; one project is too noisy to quote as a headline.

**Active scans on real IDoFT commits (8 projects, Python + Java):** 212 flaky tests confirmed (206 also in IDoFT), 28,218 test executions, 279s wall. Example: `http-request` 28/28 known OD victims; `visualee` 47/47; `freezegun` 13 confirmed (12 overlap).

## Reproduce everything

```bash
python scripts/download_datasets.py
python scripts/build_idoft_dataset.py
python scripts/enrich_idoft_sources.py
python scripts/train_ranker.py --optuna-trials 8
python scripts/eval_ranker.py
python scripts/sweep_and_verify.py --trials-per-round 12 --max-rounds 5 --seeds 0,1
python scripts/eval_generalisation.py --seeds 0,1   # budget curves, baselines, cross-language transfer
python scripts/run_idoft_e2e.py          # or --only freezegun,http-request,visualee
python scripts/export_frontend_data.py
cd frontend && npm ci && npm run build
pytest -q
```

Committed scan JSON lives in `results/scans/` and is mirrored to `frontend/public/data/` for the UI. No dashboard number is typed by hand.

## CLI

```text
jitter rank <path-or-github-url>     # risk order only, nothing is executed
  --top N  --format ids|json  --out FILE  --rev SHA  --model PATH

jitter scan <path-or-github-url>
  --rev SHA              pin a commit (required for fair IDoFT comparisons)
  --runs N               shuffled/reverse suite runs (default 5)
  --rerun-top K          top-ranked tests for targeted / stressed reruns
  --stress cpu,net|none
  --known idoft|FILE     label known flaky tests for prioritisation stats
  --static-only          rank only; never execute
  --module PATH          Maven -pl module
  --python PATH          interpreter for the project venv
  --current-env          use the calling environment (fixtures / CI)
  --out report.json
```

## GitHub Action

Puts the risk-ordered test list in a file and in the job summary. It is static only and never runs your tests. The `jitter rank` command it wraps is covered by `tests/test_scan_e2e.py`.

```yaml
- uses: actions/checkout@v4
- id: jitter
  uses: AaravPilania/Jitter@main
  with: { path: ".", top: "50" }
- run: pytest $(cat ${{ steps.jitter.outputs.order-file }})   # pytest repos; or feed it to a rerun job
```


## Resume bullets (from these numbers only)

- Built a project-grouped XGBoost flaky-test risk ranker on **253,391 IDoFT tests** (`xgb_rich`); dual-seed CV (seeds 0/1) needs **~50% of each suite** to surface 80% of known flaky tests and **~0.69×** the reruns of a random order (`dual_seed_eval.json`).
- Versus the prior hybrid (0.75×), rich-feature XGB remains ahead on the same protocol; Optuna + learning-to-rank sweeps plateaued without a CI-clear win over `xgb_rich` (`dual_seed_eval.json` decisions).
- Showed cross-language generalisation: trained only on Python, the ranker reaches 80% of known flaky tests in **46% of each Java suite vs 68% for random order** (140 unseen projects; paired Δ −0.22 [−0.27, −0.16]); Java → Python 0.55 vs 0.66 (`generalisation.json`).

## Layout

| Path | Role |
|---|---|
| `jitter/` | CLI, scanners, runners, classifier, ranker |
| `scripts/` | download → dataset → train → e2e → export |
| `results/scans/` | real scan reports |
| `data/results/ranker_cv.json` | grouped-CV metrics |
| `frontend/` | landing + dashboard over committed JSON |
| `tests/` | unit + fixture end-to-end |

## Citations

- Lam et al., iDFlakies / IDoFT — [TestingResearchIllinois/idoft](https://github.com/TestingResearchIllinois/idoft)
- Alshammari et al., FlakeFlagger — [Zenodo 5014076](https://zenodo.org/records/5014076)
- Pinto et al., and related flaky-test surveys for the static-prediction difficulty this project deliberately de-emphasises
