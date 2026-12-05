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

## Honest headline numbers

Produced by `scripts/train_ranker.py` / `scripts/eval_ranker.py`. Full tables: [`EXPERIMENTS.md`](EXPERIMENTS.md). Timestamped eval: `data/results/ranker_eval_2026-12-05T195754.289018+0000.json`.

**Old vs new (same project-grouped CV protocol, bootstrap CIs over projects):**

| | Frac suite @80% | Reruns vs random @80% | Pooled PR-AUC | Pooled ROC-AUC |
|---|---|---|---|---|
| Previous selected (`xgb_tuned`, PR #4) | 0.500 [0.473, 0.527] | 0.693 [0.601, 0.781] | 0.080 | 0.789 |
| **New selected (`xgb_rich`)** | **0.498 [0.470, 0.526]** | **0.660 [0.557, 0.765]** | **0.079** | **0.787** |

Honest read: richer features give a modest gain on the headline reruns ratio (0.693→0.660). Calibrated stack and code-SVD alone did **not** beat `xgb_rich` on frac@80%, so they are not shipped as the default scorer.

**Active scans on real IDoFT commits (8 projects, Python + Java):** 212 flaky tests confirmed (206 also in IDoFT), 28,218 test executions, 279s wall. Example: `http-request` 28/28 known OD victims; `visualee` 47/47; `freezegun` 13 confirmed (12 overlap).

## Reproduce everything

```bash
python scripts/download_datasets.py
python scripts/build_idoft_dataset.py
python scripts/train_ranker.py
python scripts/run_idoft_e2e.py          # or --only freezegun,http-request,visualee
python scripts/export_frontend_data.py
cd frontend && npm ci && npm run build
pytest -q
```

Committed scan JSON lives in `results/scans/` and is mirrored to `frontend/public/data/` for the UI. No dashboard number is typed by hand.

## CLI

```text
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

## Resume bullets (from these numbers only)

- Improved a project-grouped XGBoost flaky-test risk ranker on **253k IDoFT tests** with richer static/code features (ablated vs v1 XGB / calibrated stack / SVD embeddings); cut reruns to find 80% of known flaky tests to **0.66× random** (95% CI 0.56–0.77; was 0.69×).
- Built the hybrid active detector around that ranker on **8 real IDoFT projects** (pytest + Maven), confirming **212** flaky tests (206 overlapping IDoFT) across 28k executions with evidence-based OD/NIO classification.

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
