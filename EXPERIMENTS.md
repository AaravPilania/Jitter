# Experiment Log

ML experiments for flaky test detection using the FlakeFlagger dataset.

---

## Dataset

**Source**: FlakeFlagger (Alshammari et al., ICSE 2021)  
**URL**: https://zenodo.org/records/5014076  
**Samples**: 22,236 real tests from 24 Java projects  
**Distribution**: 811 flaky (3.6%), 21,425 non-flaky (96.4%)

---

## Experiment 1: Extractable Features + Grouped CV (PRIMARY RESULT)

**Method**: 5-fold project-level grouped cross-validation  
**Purpose**: Honest cross-project generalization (no train/test leakage)  
**Features**: 13 features extractable at scan time

### Features Used (All Extractable)

1. **Static analysis** (test smells): assertion-roulette, conditional-test-logic, eager-test, fire-and-forget, indirect-testing, mystery-guest, resource-optimism, test-run-war
2. **Code metrics**: testLength, numAsserts
3. **Execution**: ExecutionTime (from JUnit XML)
4. **Git churn**: hIndexModificationsPerCoveredLine_window10, hIndexModificationsPerCoveredLine_window50

### Results with Project-Level Grouped CV

| Metric | Mean ± Std | Range |
|--------|-----------|-------|
| **Precision** | 0.071 ± 0.089 | 0.000–0.245 |
| **Recall** | 0.171 ± 0.111 | 0.000–0.311 |
| **F1** | 0.083 ± 0.080 | 0.000–0.234 |
| **PR-AUC** | 0.070 ± 0.062 | 0.000–0.186 |
| **ROC-AUC** | 0.561 ± 0.216 | 0.232–0.827 |

### Confusion Matrix (All Folds Combined)

|  | Predicted Flaky | Predicted Stable |
|---|---|---|
| **Actually Flaky** | TP: 159 | FN: 652 |
| **Actually Stable** | FP: 2,789 | TN: 18,636 |

**Overall**: Precision 0.054, Recall 0.196, F1 0.085

### Feature Importance

1. **ExecutionTime** (0.336) — Test execution duration
2. **hIndexModificationsPerCoveredLine_window50** (0.196) — Git churn
3. **testLength** (0.137) — Test method length
4. **hIndexModificationsPerCoveredLine_window10** (0.106) — Recent git churn
5. **numAsserts** (0.077) — Number of assertions

### Analysis

**The ML model shows weak cross-project generalization** (F1 0.083). Key findings:

- **High variance** (±0.08 to ±0.11) indicates features don't transfer well across codebases
- **ExecutionTime dominates** (33.6% importance) but many repos have no execution history
- **Test smells contribute minimally** (each <4% importance)
- One fold achieved 0.0 on all metrics (test project had only 1 flaky test, impossible to generalize)

**Conclusion**: ML trained on FlakeFlagger features does not reliably generalize to unseen projects. A **static + heuristic baseline** is more practical for real-world use.

---

## Experiment 2: Random CV (Paper Reproduction - LEAKY)

**Method**: 5-fold stratified random CV  
**Purpose**: Reproduce FlakeFlagger paper methodology  
**Warning**: ⚠️ **Allows train/test samples from same project (data leakage)**

### Results vs. Paper

| Metric | Our Result | Paper Result |
|--------|------------|--------------|
| Precision | 0.44 ± 0.04 | 0.60 |
| Recall | **0.77 ± 0.02** | 0.74 |
| F1 | 0.56 ± 0.03 | 0.66 |
| ROC-AUC | **0.96 ± 0.01** | 0.86 |

### Confusion Matrix

|  | Predicted Flaky | Predicted Stable |
|---|---|---|
| **Actually Flaky** | TP: 621 | FN: 190 |
| **Actually Stable** | FP: 800 | TN: 20,625 |

**Analysis**: High performance (AUC 0.96) due to train/test samples from same projects. **This does not reflect cross-project generalization.**

---

## Comparison: ML vs. Static Heuristics

For real-world deployment where most repos have no CI history, we recommend:

### Strong Static Baseline

**Rule**: Flag tests with ≥2 of:
1. Sleep/delay patterns
2. Time dependencies (`*.now()`)
3. Randomness (`Random`, `UUID`)
4. Network calls (`HttpClient`, `requests`)
5. Concurrency (`Thread`, `async`)
6. Shared state (`static`, `@BeforeClass`)

**Advantages**:
- Works on any codebase without CI history
- Zero false negatives on pattern-matching
- Interpretable root causes
- No training required

**Limitation**: Cannot estimate probability, only binary flag.

---

## Recommendations

1. **For repos with CI history**: Use ML model (F1 0.083) as weak signal + static analysis
2. **For repos without CI history**: Use **static-only mode** (pattern detection)
3. **For prioritization**: Rank by (detected_patterns × execution_time)
4. **Be transparent**: Report "STATIC_ONLY" when no execution data available

---

## Honest Takeaway

**Cross-project flaky test prediction remains an open problem.** Our honest evaluation (F1 0.083) shows that features extracted from one set of projects do not reliably generalize to unseen projects, even with proper imbalance handling and cross-validation.

The FlakeFlagger paper's strong results (F1 0.66) used **random CV splits that allow leakage**. When we apply proper project-level splits, performance drops significantly.

**Jitter therefore prioritizes static analysis + heuristics** over overselling weak ML predictions.
