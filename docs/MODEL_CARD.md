# Model card — Jitter flaky-test risk ranker

## Model details
- **Name:** `xgb_rich` (XGBoost + richer static/source features + within-project relative ranks)
- **Selected by:** lowest mean fraction of suite to reach 80% of known flaky tests under project-grouped CV; dual-seed + Optuna/LTR sweeps did not displace it
- **Training data:** IDoFT `py-data.csv` + `pr-data.csv` (Java `ID` / NonDex excluded); 253,391 tests / 3,822 known flaky / 459 projects
- **Task:** rank tests within a project by flakiness risk so active reruns find flakes earlier
- **Features:** 52 static/source signals + 51 within-project relative ranks
- **Intended use:** `jitter scan` prioritisation only — confirmation still comes from executing the suite
- **Artifact:** `jitter/assets/ranker.joblib`. Holdout: `data/models/ranker_e2e_holdout.joblib`

## Metrics
### Primary train/eval (seed 0, committed)
Source: `data/results/ranker_eval.json` / `ranker_eval_2026-12-05T195754.289018+0000.json`

| | Frac suite @80% | Reruns vs random @80% | PR-AUC | ROC-AUC |
|---|---|---|---|---|
| Previous (`xgb_tuned`, PR #4) | 0.500 [0.473, 0.527] | 0.693 [0.601, 0.781] | 0.080 | 0.789 |
| **Shipped (`xgb_rich`)** | **0.498 [0.470, 0.526]** | **0.660 [0.557, 0.765]** | **0.079** | **0.787** |

### Dual-seed verification (independent CV shuffles)
Source: `data/results/dual_seed_eval.json`

| Seed | Frac@80% | Ratio@80% |
|---|---|---|
| 0 | 0.504 [0.477, 0.531] | 0.704 [0.601, 0.795] |
| 1 | 0.500 [0.473, 0.528] | 0.680 [0.574, 0.781] |

Seeds agree. Extended Optuna (clf + ranking objectives) plateaued; LTR and train-only priors did not clear the keep rule vs `xgb_rich`.

### Category classifier — experimental
Accuracy 0.618 ± 0.071, macro-F1 0.247 ± 0.035. Still weak.

### Held-out e2e
freezegun with holdout model: 67 vs 87.2 tests to 80% of known flaky (`e2e_holdout_freezegun.json`).

## Limitations
- Positive-unlabelled IDoFT labels
- Headline is within-project ranking, not cross-project detection
- No temporal flake history in IDoFT exports
- Does not replace active detection

## Reproduce
```bash
python scripts/train_ranker.py --optuna-trials 8
python scripts/eval_ranker.py
python scripts/sweep_and_verify.py --trials-per-round 12 --max-rounds 5 --seeds 0,1
```

Generated: 2026-12-05T20:30:18.870842+00:00
