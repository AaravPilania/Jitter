# Experiment Log

ML experiments for flaky test detection.

## Real Data Training: FlakeFlagger Dataset

**Date**: 2026-12-05T14:58:56.348669  
**Dataset**: FlakeFlagger (Alshammari et al., ICSE 2021)  
**Source**: https://zenodo.org/records/5014076  
**Samples**: 22236 (811 flaky, 21425 non-flaky)  
**Projects**: 24  
**Method**: 5-fold grouped cross-validation (project-level)

### Baseline Models (mean ± std)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|-------|-----------|--------|-------|--------|---------|
| keyword_vocabulary | 0.041±0.029 | 1.000±0.000 | 0.077±0.053 | 0.040±0.028 | 0.500±0.006 |
| combined_heuristic | 0.089±0.062 | 0.074±0.043 | 0.078±0.046 | 0.045±0.032 | 0.515±0.019 |

### Advanced Models (mean ± std)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Calibration |
|-------|-----------|--------|-------|--------|---------|-------------|
| xgboost | 0.123±0.136 | 0.032±0.031 | 0.050±0.051 | 0.093±0.078 | 0.604±0.188 | 0.045±0.029 |
| lightgbm | 0.132±0.111 | 0.105±0.156 | 0.071±0.067 | 0.096±0.075 | 0.609±0.190 | 0.057±0.041 |
| random_forest ⭐ | 0.129±0.169 | 0.023±0.025 | 0.038±0.042 | 0.120±0.112 | 0.638±0.239 | 0.044±0.028 |

**Best Model**: random_forest

### Top Features

- **ExecutionTime**: 0.1581
- **projectSourceLinesCovered**: 0.1504
- **projectSourceClassesCovered**: 0.1436
- **numCoveredLines**: 0.0904
- **testLength**: 0.0787

### Methodology

- Real features extracted by FlakeFlagger framework
- Project-level grouped cross-validation (no data leakage)
- 22,236 real tests from 24 projects
- Features include: test smells, execution time, coverage, code churn, dependencies
