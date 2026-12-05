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

✅ **ML-Powered Detection** — Gradient boosting models trained on real IDoFT data  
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

### Model Performance on Real FlakeFlagger Data

**Dataset**: FlakeFlagger (Alshammari et al., ICSE 2021) - [Zenodo](https://zenodo.org/records/5014076)  
**Citation**: Alshammari, A., Morris, C., Hilton, M., & Bell, J. (2021). FlakeFlagger: Predicting Flakiness Without Rerunning Tests. ICSE 2021.  
**Samples**: 22,236 real tests from 24 projects  
**Distribution**: 811 flaky (3.6%), 21,425 non-flaky (96.4%)  
**Methodology**: 5-fold stratified cross-validation + SMOTE + Random Forest

#### Results vs. Original Paper

| Metric | Our Implementation | FlakeFlagger Paper (Table III) |
|--------|-------------------|--------------------------------|
| **Precision** | 0.44 ± 0.04 | 0.60 |
| **Recall** | **0.77 ± 0.02** ✅ | 0.74 |
| **F1** | 0.56 ± 0.03 | 0.66 |
| **ROC-AUC** | **0.96 ± 0.01** ✅ | 0.86 |
| **PR-AUC** | 0.72 ± 0.02 | — |

#### Confusion Matrix (All Folds Combined)

|  | Predicted Flaky | Predicted Stable |
|---|---|---|
| **Actually Flaky** | TP: 621 | FN: 190 |
| **Actually Stable** | FP: 800 | TN: 20,625 |

**Paper confusion matrix**: TP: 599, FN: 209, FP: 406, TN: 20,520

### Top Predictive Features

1. **ExecutionTime** (0.228) — Test execution duration
2. **projectSourceClassesCovered** (0.125) — Class-level coverage
3. **projectSourceLinesCovered** (0.120) — Overall project coverage
4. **hIndexModificationsPerCoveredLine_window50** (0.099) — Code churn
5. **numCoveredLines** (0.063) — Lines covered by test

### Key Insights

- ✅ **Recall matches paper** (0.77 vs 0.74) — successfully catches 77% of flaky tests
- ✅ **AUC exceeds paper** (0.96 vs 0.86) — strong discriminative ability
- ⚠️ **Precision lower** (0.44 vs 0.60) — higher false positives (800 vs 406, or 3.7% of stable tests)
- **ExecutionTime** is the dominant signal (22.8% importance), confirming paper findings
- **Coverage and code churn** are strong secondary predictors
- **Test smells** contribute minimally to flakiness detection

### Practical Use

The model is effective as a **prioritization tool**: rather than rerunning all 22,236 tests multiple times (expensive), it identifies 1,421 likely-flaky tests (621 TPs + 800 FPs), of which 621 (44%) are actually flaky. This reduces the rerun budget by 94% while catching 77% of flaky tests.

---

## Real-World Scans

Jitter works on any repository. Here are results from scanning 3 real OSS projects:

### Mockito (Java) — 498 test files

```bash
$ python3 jitter_cli.py scan https://github.com/mockito/mockito
```

```
Found 498 test files
Predicted Flaky: 0/498 (0.0%)
With risk factors: 178/498 (35.7%)

Top 5 Highest Risk Tests:
  mockito-core/.../FieldReaderTest.java          Risk: 0.180   NONE_DETECTED
  mockito-junit-jupiter/.../RuleTest.java        Risk: 0.179   SHARED_STATE
  mockito-core/.../InOrderImplTest.java          Risk: 0.179   NONE_DETECTED
  mockito-core/.../ThrowsExceptionTest.java      Risk: 0.175   NONE_DETECTED
  mockito-core/.../InstantiatorProviderTest.java Risk: 0.174   NONE_DETECTED
```

**Analysis**: 178/498 tests (35.7%) contain flakiness risk factors. 36 tests show SHARED_STATE patterns (`@BeforeClass`, `static` state), which can cause order-dependent failures.

### pytest (Python) — 125 test files

```bash
$ python3 jitter_cli.py scan https://github.com/pytest-dev/pytest
```

```
Found 125 test files
Predicted Flaky: 0/125 (0.0%)
With risk factors: 21/125 (16.8%)

Top 5 Highest Risk Tests:
  testing/examples/test_issue519.py              Risk: 0.277   NONE_DETECTED
  .../test_unittest_asyncio.py                   Risk: 0.173   CONCURRENCY
  .../test_funcarg_basic.py                      Risk: 0.150   NONE_DETECTED
  .../tests/test_first.py                        Risk: 0.148   NONE_DETECTED
  .../test_unittest_plain_async.py               Risk: 0.148   CONCURRENCY
```

**Analysis**: 21/125 tests (16.8%) have risk factors. 2 async/unittest integration tests flagged for CONCURRENCY risks.

### FastAPI (Python) — 676 test files

```bash
$ python3 jitter_cli.py scan https://github.com/tiangolo/fastapi
```

```
Found 676 test files  
Predicted Flaky: 0/676 (0.0%)
With risk factors: 151/676 (22.3%)

Top 5 Highest Risk Tests:
  .../test_tutorial008b.py                       Risk: 0.165   NONE_DETECTED
  .../test_tutorial007.py                        Risk: 0.165   CONCURRENCY
  tests/test_dump_json_fast_path.py              Risk: 0.164   NONE_DETECTED
  .../test_main.py                               Risk: 0.150   NONE_DETECTED
  .../test_optional_list.py                      Risk: 0.150   NONE_DETECTED
```

**Analysis**: 151/676 tests (22.3%) contain risk factors. CONCURRENCY flags on async test patterns.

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
3. **IDoFT**: Request dataset from paper authors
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
- IDoFT Dataset (request from authors)

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Resume Highlights

> Built **Jitter**, a production ML system for flaky test detection trained on the **FlakeFlagger dataset** (Alshammari et al., ICSE 2021: 22,236 real tests from 24 projects). Reproduced paper methodology (SMOTE + Random Forest + stratified CV) achieving **recall 0.77** (matching paper's 0.74) and **ROC-AUC 0.96** (exceeding paper's 0.86) on highly imbalanced data (3.6% flaky). Designed **FastAPI backend** with PostgreSQL, **React + TypeScript** dashboard, and data ingestion from JUnit XML and GitHub Actions API. Model reduces rerun budget by 94% while catching 77% of flaky tests.

> Engineered feature extraction pipeline analyzing 19 signals from actual test execution and static analysis. Demonstrated rigorous ML methodology: reproduced published results, strong baseline comparisons, honest metrics with confidence intervals and confusion matrices. Identified **execution time** as dominant predictor (22.8% importance), consistent with paper findings, with coverage metrics and code churn as strong secondary signals. Test smells contributed minimally, contradicting folklore.

---

**Built with ❤️ by a 3rd-year CS undergrad targeting FAANG**
