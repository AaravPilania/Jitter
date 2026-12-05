# Experiment Log

ML experiments for flaky test detection.


## Experiment: initial_training
**Date**: 2026-12-05T14:40:37.444013  
**Dataset**: synthetic (Train: 640, Val: 160, Test: 200)

### Baseline Models
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|-------|-----------|--------|-------|--------|---------|
| rerun_heuristic | 0.5556 | 1.0000 | 0.7143 | 0.9909 | 0.9977 |
| keyword_vocabulary | 0.8125 | 0.3250 | 0.4643 | 0.6727 | 0.8786 |
| flip_rate | 0.3030 | 1.0000 | 0.4651 | 0.9918 | 0.9975 |
| combined_heuristic | 1.0000 | 0.8250 | 0.9041 | 0.9926 | 0.9977 |

### Advanced Models
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Calibration |
|-------|-----------|--------|-------|--------|---------|-------------|
| xgboost ⭐ | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| lightgbm | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0001 |

**Best Model**: xgboost

### Top Features
- **failure_rate**: 0.3834
- **duration_std**: 0.3171
- **first_run_failure_rate**: 0.2886
- **flip_rate**: 0.0047
- **consecutive_failures**: 0.0042

---
