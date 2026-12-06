# Contributing & Team Collaboration Guide

**Project:** Customer Churn Prediction & Retention Intelligence Platform  
**Program:** DEPI (Digital Egypt Pioneers Initiative) — Graduation Capstone (`Microsoft Azure Machine Learning`)  
**Repository:** `https://github.com/Amalmohamed64/Customer-Churn-Prediction-Retention-.git`

---

## 1. Team Ownership Matrix

Each team member owns a clear vertical slice of the codebase and deliverables to minimize merge conflicts and ensure full accountability during the DEPI defense. *(Non-leader tracks may be swapped by mutual agreement before starting feature work.)*

| Team Member | Role | Feature Branch | Owned Files & Deliverables |
| :--- | :--- | :--- | :--- |
| **Amal Mohamed Abdelaleem** *(Team Leader)* | Architecture, Pipeline Integration, MLflow & DevOps | `feat/pipeline-mlflow-ops` | `run_pipeline.py`, `predict.py`, `src/config.py`, `tests/test_pipeline.py`, `.github/`, `CONTRIBUTING.md`, `README.md` |
| **Amira Hassan Elshabrawy** | Data Engineering, Quality Audit & EDA | `feat/data-engineering-eda` | `data/`, `src/data_loader.py`, `src/eda.py`, `reports/EDA_Report.md`, `reports/data_quality_audit.json`, `reports/eda_summary.json`, `reports/figures/01..04_*.png` |
| **Salma Ahmed Hussien** | Feature Engineering, Encoding, Scaling, MI Selection & PCA | `feat/feature-engineering-pca` | `src/features.py`, `reports/feature_selection_ranking.csv`, `reports/pca_summary.json`, `reports/figures/05..07_*.png` |
| **Sara Karam Saeed** | Model Training, Class Imbalance Mitigation & Hyperparameter Tuning | `feat/modeling-imbalance-tuning` | `src/modeling.py`, `models/`, `reports/mlflow_experiment_history.csv` |
| **AbdElrahman Hossam Shaban** | Evaluation, Diagnostics, Retention Insights & Deliverables | `feat/evaluation-insights-deliverables` | `src/evaluate.py`, `reports/Model_Comparison_Report.md`, `reports/evaluation_summary.json`, `reports/figures/08..14_*.png`, `notebooks/`, `presentation/`, `infographic/`, `scripts/` |

---

## 2. Onboarding Setup (First-Time Clone)

Run these commands once on your local machine:

```bash
# 1. Clone the repository
git clone https://github.com/Amalmohamed64/Customer-Churn-Prediction-Retention-.git
cd Customer-Churn-Prediction-Retention-

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install project dependencies
pip install -r requirements.txt

# 4. Verify the test suite passes on main
pytest tests/ -v

# 5. Create your assigned feature branch from main
git checkout -b feat/<your-track-branch>
```

---

## 3. GitHub Flow & Pull Request Workflow

1. **`main` stays always green and releasable.** Never commit or push directly to `main`.
2. **Pull latest `main` before starting work:**
   ```bash
   git checkout main
   git pull origin main
   git checkout feat/<your-track-branch>
   git merge main
   ```
3. **Follow Conventional Commits** so history stays readable:
   - `feat(data): ...` — new data cleaning or EDA analysis
   - `feat(features): ...` — feature engineering, encoding, MI, or PCA updates
   - `feat(modeling): ...` — model training, SMOTE, or tuning updates
   - `feat(evaluation): ...` — metrics, diagnostics, or retention insights
   - `fix(<scope>): ...` — bug fixes
   - `docs: ...` — README, reports, presentation, or infographic updates
   - `test: ...` — unit or leakage tests
4. **Verify before pushing:**
   ```bash
   pytest tests/ -v
   python predict.py
   ```
5. **Open a Pull Request into `main`:**
   - Fill out `.github/PULL_REQUEST_TEMPLATE.md`.
   - Wait for GitHub Actions CI (`CI - Pipeline & Leakage Tests`) to pass.
   - Request review from the Team Leader (**Amal Mohamed Abdelaleem**) before merging.

---

## 4. MLflow Collaboration Rule (Important)

- Do **not** commit `mlflow.db` or `mlruns/`. SQLite databases and MLflow artifact metadata embed machine-specific absolute paths (e.g., `file:///D:/...`) and cause binary merge conflicts across teammates.
- To inspect the interactive MLflow UI locally, regenerate the local store at any time:
  ```bash
  python run_pipeline.py
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```
- Always commit the portable experiment ledger in [`reports/mlflow_experiment_history.csv`](reports/mlflow_experiment_history.csv) whenever experiments are updated.
