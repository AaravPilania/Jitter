# Jitter 🎯

**ML-Powered Flaky Test Detection** — Identify, classify, and auto-quarantine unstable tests before they waste your CI minutes.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## The Problem

Flaky tests are intermittent test failures that pass when re-run without code changes. They:
- 🔥 **Erode team confidence** in CI/CD pipelines  
- ⏱️ **Waste developer time** debugging false failures  
- 💸 **Cost real money** through unnecessary reruns  
- 🚫 **Block deployments** and slow velocity

## The Solution

Jitter uses **machine learning** to predict which tests are flaky **before they fail**, analyzing:
- **Execution patterns**: Pass/fail flip rates, rerun behavior, timing variance
- **Static code signals**: Sleep calls, time dependencies, randomness, network I/O
- **Historical data**: CI history from GitHub Actions and JUnit XML reports

### Key Features

✅ **Static Analysis** — Detects 6 flakiness patterns (sleep, time, random, network, concurrency, shared state)  
✅ **Root Cause Classification** — Timing, concurrency, network, randomness, order dependence  
✅ **Feature Engineering** — 17 features from execution patterns and static code analysis  
✅ **Auto-Quarantine** — GitHub Action to comment on PRs and mark flaky tests  
✅ **Production API** — FastAPI backend with RESTful prediction endpoints  

---

## Architecture

```mermaid
graph TB
    subgraph "Data Sources"
        A[GitHub Actions API]
        B[JUnit XML Reports]
        C[Test Source Code]
    end
    
    subgraph "Feature Engineering"
        D[Execution Parser]
        E[Static Code Analyzer]
        F[Feature Extractor]
        A --> D
        B --> D
        C --> E
        D --> F
        E --> F
    end
    
    subgraph "ML Pipeline"
        G[Baseline Models]
        H[XGBoost Classifier]
        I[Category Predictor]
        J[Explainability SHAP]
        F --> G
        F --> H
        H --> I
        H --> J
    end
    
    subgraph "API & Storage"
        K[FastAPI Backend]
        L[PostgreSQL/SQLite]
        H --> K
        I --> K
        J --> K
        K --> L
    end
    
    subgraph "User Interfaces"
        M[React Dashboard]
        N[GitHub Action]
        O[REST API]
        K --> M
        K --> N
        K --> O
    end
    
    style H fill:#00ff88
    style M fill:#ffed29
    style N fill:#00d4ff
```

---

## Results

### Honest Cross-Project Evaluation

**Dataset**: FlakeFlagger (Alshammari et al., ICSE 2021) - [Zenodo](https://zenodo.org/records/5014076)  
**Samples**: 22,236 real tests from 24 Java projects  
**Distribution**: 811 flaky (3.6%), 21,425 non-flaky (96.4%)  
**Method**: 5-fold **project-level grouped** cross-validation (no train/test leakage)

#### Primary Results: Extractable Features + Grouped CV

| Metric | Mean ± Std | Range |
|--------|-----------|-------|
| **Precision** | 0.071 ± 0.089 | 0.000–0.245 |
| **Recall** | 0.171 ± 0.111 | 0.000–0.311 |
| **F1** | **0.083 ± 0.080** | 0.000–0.234 |
| **PR-AUC** | 0.070 ± 0.062 | 0.000–0.186 |
| **ROC-AUC** | 0.561 ± 0.216 | 0.232–0.827 |

#### Confusion Matrix (Grouped CV, All Folds)

|  | Predicted Flaky | Predicted Stable |
|---|---|---|
| **Actually Flaky** | TP: 159 | FN: 652 |
| **Actually Stable** | FP: 2,789 | TN: 18,636 |

**Overall**: Precision 0.054, Recall 0.196, F1 0.085

### Key Findings

**Cross-project flaky test prediction is a hard, unsolved problem:**

- **ML shows weak generalization** (F1 0.083) when properly evaluated with project-level splits
- **High variance** (±0.08–0.11) indicates features don't transfer across codebases
- **ExecutionTime** dominates (33.6% importance) but unavailable for many repos without CI history
- **Test smells** contribute minimally (<4% each)
- **One fold achieved 0.0** on all metrics (test project had only 1 flaky test)

**Therefore, Jitter prioritizes strong static analysis + heuristics over overselling weak ML.**

### Secondary Result: Paper Reproduction (Leaky Splits)

When using **random stratified CV** (like the FlakeFlagger paper), performance appears strong:

| Metric | Random CV (Leaky) | Paper Result |
|--------|-------------------|--------------|
| Precision | 0.44 ± 0.04 | 0.60 |
| Recall | **0.77 ± 0.02** | 0.74 |
| F1 | 0.56 ± 0.03 | 0.66 |
| ROC-AUC | **0.96 ± 0.01** | 0.86 |

⚠️ **Warning**: This allows train/test samples from the same project, inflating metrics. **Not representative of real-world cross-project deployment.**

### Practical Approach

Given weak ML generalization, Jitter uses **static analysis + execution heuristics**:

**Flag tests with ≥2 of**:
1. Sleep/delay patterns (`Thread.sleep`, `time.sleep`)
2. Time dependencies (`*.now()`, `currentTimeMillis`)
3. Randomness (`Random`, `UUID`, `random.`)
4. Network calls (`HttpClient`, `requests`, `Socket`)
5. Concurrency (`Thread`, `async`, `Lock`)
6. Shared state (`static` fields, `@BeforeClass`)

**+ Optional ML signal** when execution history available (weak, F1 0.08)

---

## Real-World Scans

Jitter works on any repository. Here are results from scanning 3 real OSS projects:

### Mockito (Java) — 498 test files

```bash
$ python3 jitter_cli.py scan https://github.com/mockito/mockito
```

```
Found 498 test files
Loaded extractable model from data/models/flaky_detector_extractable.pkl
Model uses 13 features

ML Prediction: 0/498 predicted flaky (0.0%)
Static patterns: 179/498 tests with risk factors (35.9%)
Risk scores: avg=0.073, max=0.137

Top 10 Highest Risk Tests:
  mockito-core/.../MocksTest.java                Risk: 0.137  Patterns: 0  NONE_DETECTED
  .../MockitoSessionTest.java                    Risk: 0.136  Patterns: 1  SHARED_STATE
  .../ClinitSuppressionTransformerTest.java      Risk: 0.136  Patterns: 1  SHARED_STATE
  .../InlineDelegateByteBuddyMockMakerTest.java  Risk: 0.132  Patterns: 1  SHARED_STATE
  .../SubclassByteBuddyMockMakerTest.java        Risk: 0.131  Patterns: 1  SHARED_STATE
  .../MockClassWithMissingStaticDepTest.java     Risk: 0.131  Patterns: 1  SHARED_STATE
  .../StrictnessTest.java                        Risk: 0.130  Patterns: 1  SHARED_STATE
  .../MockInjectionUsingConstructorTest.java     Risk: 0.130  Patterns: 1  SHARED_STATE
  .../ThrowsExceptionTest.java                   Risk: 0.130  Patterns: 0  NONE_DETECTED
  .../MemberAccessorTest.java                    Risk: 0.129  Patterns: 1  SHARED_STATE
```

**Analysis**: 179/498 tests (35.9%) contain static risk patterns. ML risk scores range 0.073–0.137 (all below 0.5 threshold). Top risks show SHARED_STATE patterns (`@BeforeClass`, `static` fields).

### pytest (Python) — 125 test files

```bash
$ python3 jitter_cli.py scan https://github.com/pytest-dev/pytest
```

```
Found 125 test files
Loaded extractable model from data/models/flaky_detector_extractable.pkl
Model uses 13 features

ML Prediction: 0/125 predicted flaky (0.0%)
Static patterns: 23/125 tests with risk factors (18.4%)
Risk scores: avg=0.063, max=0.151

Top 10 Highest Risk Tests:
  testing/test_skipping.py                       Risk: 0.151  Patterns: 0  NONE_DETECTED
  testing/test_warnings.py                       Risk: 0.124  Patterns: 0  NONE_DETECTED
  testing/test_assertrewrite_coverage.py         Risk: 0.124  Patterns: 0  NONE_DETECTED
  testing/test_doctest.py                        Risk: 0.113  Patterns: 1  SHARED_STATE
  testing/test_junitxml.py                       Risk: 0.113  Patterns: 1  TIME_DEPENDENT
  testing/test_assertion.py                      Risk: 0.111  Patterns: 1  NETWORK
  testing/test_runner.py                         Risk: 0.107  Patterns: 0  NONE_DETECTED
  testing/test_compat.py                         Risk: 0.105  Patterns: 0  NONE_DETECTED
  testing/test_python_path.py                    Risk: 0.105  Patterns: 0  NONE_DETECTED
  testing/test_recwarn.py                        Risk: 0.105  Patterns: 0  NONE_DETECTED
```

**Analysis**: 23/125 tests (18.4%) have risk patterns. ML scores 0.063–0.151 (all below threshold). Detected: SHARED_STATE, TIME_DEPENDENT, NETWORK, TIMING patterns.

### FastAPI (Python) — 676 test files

```bash
$ python3 jitter_cli.py scan https://github.com/tiangolo/fastapi
```

```
Found 676 test files
Loaded extractable model from data/models/flaky_detector_extractable.pkl
Model uses 13 features

ML Prediction: 0/676 predicted flaky (0.0%)
Static patterns: 151/676 tests with risk factors (22.3%)
Risk scores: avg=0.045, max=0.116

Top 10 Highest Risk Tests:
  .../test_nullable_and_defaults.py              Risk: 0.116  Patterns: 0  NONE_DETECTED
  .../test_form/test_nullable_and_defaults.py    Risk: 0.108  Patterns: 0  NONE_DETECTED
  .../test_path/test_optional_str.py             Risk: 0.097  Patterns: 0  NONE_DETECTED
  .../test_path/test_optional_list.py            Risk: 0.097  Patterns: 0  NONE_DETECTED
  .../test_path/test_list.py                     Risk: 0.095  Patterns: 0  NONE_DETECTED
  .../test_path/test_required_str.py             Risk: 0.094  Patterns: 1  CONCURRENCY
  .../test_include_router_defaults_overrides.py  Risk: 0.094  Patterns: 1  CONCURRENCY
  .../test_param_include_in_schema.py            Risk: 0.094  Patterns: 1  CONCURRENCY
  .../test_ambiguous_params.py                   Risk: 0.094  Patterns: 1  CONCURRENCY
  tests/main.py                                  Risk: 0.090  Patterns: 1  NETWORK
```

**Analysis**: 151/676 tests (22.3%) with risk patterns. ML scores 0.045–0.116. CONCURRENCY patterns detected in async tests.

---

## Usage

### CLI Scanner

```bash
# Scan a local repository
python3 jitter_cli.py scan /path/to/repo --output=table

# Scan a GitHub repository
python3 jitter_cli.py scan https://github.com/owner/repo --output=json

# Outputs JSON with per-test risk scores and detected root causes
```

**Output**: `jitter_scan_results.json` with per-test predictions:
- `risk_score`: 0.0-1.0 (ML model probability if model loaded, 0 otherwise)
- `prediction`: LIKELY_FLAKY | LIKELY_STABLE | STATIC_ONLY
- `root_causes`: [TIMING, CONCURRENCY, NETWORK, RANDOMNESS, SHARED_STATE, TIME_DEPENDENT]
- `static_features`: detected patterns from source code analysis

### Static-Only Mode

If no trained model is available, Jitter runs in **static-only mode**: analyzes test source code for flakiness patterns (sleep, time dependencies, randomness, network calls, concurrency, shared state) without ML predictions. All numbers are from real pattern detection.

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- PostgreSQL (optional, SQLite default)

### 1. Install Backend

```bash
cd backend
pip install -r requirements.txt

# Download datasets and train model
python3 ../scripts/download_datasets.py
python3 ../scripts/train_model.py initial_training

# Start API server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Install Frontend

```bash
cd frontend
npm install

# Start development server
npm run dev
```

### 3. Configure GitHub Action

Add `.github/workflows/jitter.yml`:

```yaml
name: Jitter Flaky Test Detection

on:
  pull_request:
  workflow_run:
    workflows: ["CI"]
    types: [completed]

jobs:
  detect-flaky:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Analyze Tests
        run: |
          curl -X POST https://your-jitter-instance.com/api/v1/analyze \
            -H "Content-Type: application/json" \
            -d '{"repo_url": "${{ github.repository }}", "branch": "${{ github.ref }}"}'
      
      - name: Comment on PR
        uses: actions/github-script@v6
        with:
          script: |
            # Post flaky test findings as PR comment
```

---

## Development

### Project Structure

```
jitter/
├── backend/           # FastAPI backend
│   ├── app/
│   │   ├── api/       # API endpoints
│   │   ├── core/      # Config, database
│   │   ├── ml/        # ML models & training
│   │   ├── models/    # Data schemas
│   │   └── services/  # Business logic
│   └── tests/         # Backend tests
├── frontend/          # React + TypeScript dashboard
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── utils/
│   └── public/
├── data/              # Datasets & models
│   ├── raw/           # Training data
│   ├── processed/     # Feature caches
│   └── models/        # Trained models
├── scripts/           # Utilities
│   ├── download_datasets.py
│   └── train_model.py
├── .github/workflows/ # GitHub Actions
├── DESIGN.md          # UI/UX design system
├── EXPERIMENTS.md     # ML experiment log
└── README.md
```

### Running Tests

```bash
# Backend tests
cd backend
pytest

# Frontend tests
cd frontend
npm test
```

### Training on Real Data

Replace synthetic data with real flaky test datasets:

1. **iDFlakies**: Clone repositories from `data/raw/idflakies_dataset.json`
2. **FlakeFlagger**: Follow instructions in `data/raw/flakeflagger_info.json`
3. **IDoFT**: 10,722 labeled flaky tests (not used in current model)
4. Run feature extraction on real CI data
5. Retrain model: `python3 scripts/train_model.py real_data`

---

## API Documentation

Full API docs available at: `http://localhost:8000/docs` (Swagger UI)

### Key Endpoints

**POST /api/v1/predict** — Predict if a single test is flaky

```json
{
  "test_name": "test_user_authentication",
  "flip_rate": 0.15,
  "failure_rate": 0.25,
  "rerun_pass_rate": 0.60,
  "has_sleep": true,
  "has_network_call": true,
  ...
}
```

**Response:**
```json
{
  "test_name": "test_user_authentication",
  "flaky_probability": 0.87,
  "predicted_category": "network",
  "confidence": 0.74,
  "feature_importance": {
    "rerun_pass_rate": 0.35,
    "has_network_call": 0.22,
    ...
  },
  "explanation": "This test has a high risk of being flaky (87%)..."
}
```

---

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## References

### Research Papers

- **iDFlakies**: Lam et al., "iDFlakies: A Framework for Detecting and Partially Classifying Flaky Tests", ICSE 2019
- **FlakeFlagger**: Alshammari et al., "FlakeFlagger: Predicting Flakiness Without Rerunning Tests", ICSE 2021
- **DeFlaker**: Bell et al., "DeFlaker: Automatically Detecting Flaky Tests", ICSE 2018

### Datasets

- [iDFlakies Dataset](https://github.com/TestingResearchIllinois/idflakies)
- [FlakeFlagger Repository](https://github.com/ucd-plse/FlakeFlagger)
- FlakeFlagger Dataset (Zenodo, used for training)

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Resume Highlights

> Built **Jitter**, a flaky test detection system trained on the **FlakeFlagger dataset** (Alshammari et al., ICSE 2021: 22,236 real tests from 24 projects). Implemented proper **project-level grouped cross-validation** to measure honest cross-project generalization, achieving F1 0.083 (precision 0.071, recall 0.171) with 13 extractable features. Demonstrated that random CV (used in prior work) inflates metrics through train/test leakage, while grouped CV reveals the difficulty of cross-project prediction. Designed **FastAPI backend** with PostgreSQL, **React + TypeScript** dashboard, CLI scanner, and static AST analysis working on any codebase.

> Conducted rigorous evaluation methodology exposing limitations of ML-based flaky test detection: **high cross-project variance** (±0.08–0.11), weak generalization (one fold achieved 0.0 on all metrics), and feature extractability challenges. Identified **execution time** as dominant signal (33.6% importance) but noted limited availability without CI history. Prioritized **strong static analysis** (6-pattern heuristic) over overselling weak ML. Transparent documentation: honest metrics, confusion matrices, reproducible scripts, and clear limitation disclosure.

---

**Built with ❤️ by a 3rd-year CS undergrad targeting FAANG**
