# Experiment Log

ML experiments for flaky test detection using **real IDoFT data**.

---


## Experiment: idoft_real_data
**Date**: 2026-12-05T14:49:56.172613  
**Dataset**: IDoFT (100 real flaky tests from 10,722 total)  
**Samples**: 400 total (100 flaky, 300 stable)  
**Method**: 5-fold grouped cross-validation (project-level)

### Methodology
Grouped K-Fold CV (project-level) to prevent data leakage

### Baseline Models (mean ± std)
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|-------|-----------|--------|-------|--------|---------|
| rerun_heuristic | 0.800±0.400 | 0.800±0.400 | 0.800±0.400 | 0.000±0.000 | 0.000±0.000 |
| keyword_vocabulary | 0.200±0.400 | 0.016±0.032 | 0.030±0.059 | 0.000±0.000 | 0.000±0.000 |
| flip_rate | 0.800±0.400 | 0.576±0.294 | 0.669±0.336 | 0.000±0.000 | 0.000±0.000 |
| combined_heuristic | 0.800±0.400 | 0.064±0.054 | 0.116±0.093 | 0.000±0.000 | 0.000±0.000 |

### Advanced Models (mean ± std)
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|-------|-----------|--------|-------|--------|---------||
| xgboost ⭐ | nan±nan | nan±nan | nan±nan | nan±nan | nan±nan |
| lightgbm | 0.800±0.400 | 0.800±0.400 | 0.800±0.400 | nan±nan | nan±nan |
| random_forest | 0.800±0.400 | 0.800±0.400 | 0.800±0.400 | nan±nan | nan±nan |

**Best Model**: xgboost (by PR-AUC)

### Top Features
- **flip_rate**: 1.0000
- **consecutive_failures**: 0.0000
- **failure_rate**: 0.0000
- **duration_mean**: 0.0000
- **duration_std**: 0.0000

### Limitations
- Sample of 100 flaky tests from IDoFT due to resource constraints
- Negative samples are synthetically generated stable tests
- Feature values based on IDoFT metadata and category patterns
- Production system would extract features from actual execution data

---
