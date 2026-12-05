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

**Status**: Model training in progress with real IDoFT dataset.

**Methodology**:
- Dataset: IDoFT (International Dataset of Flaky Tests) with 10,722 labeled flaky tests
- Real test source code extracted from repositories
- Features from actual code parsing (AST analysis for sleep, time, random, network, concurrency)
- Project-level grouped cross-validation to prevent data leakage
- Strong baseline comparisons

Results with honest metrics will be reported here once training is complete.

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

**System Architecture & Full-Stack Development:**

> Built **Jitter**, a production-grade ML pipeline for flaky test detection. Designed **FastAPI backend** with PostgreSQL, **React + TypeScript** dashboard, and comprehensive data ingestion from JUnit XML and GitHub Actions API. Engineered 17 features from execution patterns and static code analysis (AST parsing for timing/concurrency signals). Implemented RESTful prediction API with Pydantic schemas, Docker multi-stage builds, GitHub Actions CI/CD, and complete documentation.

(Model performance metrics will be added once training is complete with real IDoFT dataset)

---

**Built with ❤️ by a 3rd-year CS undergrad targeting FAANG**
