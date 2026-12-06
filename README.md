# Customer Churn Prediction & Retention Intelligence Platform

**DEPI (Digital Egypt Pioneers Initiative) — Graduation Capstone Project**  
**Track:** `Microsoft Azure Machine Learning`  
**Team Leader:** `Amal Mohamed Abdelaleem`

An end-to-end Machine Learning classification and retention intelligence platform that predicts subscription customer churn, tracks all experiments in MLflow, mitigates class imbalance and overfitting, and surfaces interpretable churn drivers for proactive retention interventions.

---

## 1. Problem Statement & Project Objective

- **Business Problem:** A subscription-based company wants to identify customers at high risk of leaving so its retention team can prioritize proactive interventions before revenue is lost (`26.54%` historical churn rate across `7,043` customers).
- **Project Objective:** Build a leak-free, end-to-end classification solution that predicts churn accurately across imbalanced data and translates model behavior into concrete, interpretable retention insights.

---

## 2. System Architecture & End-to-End Workflow

![System Architecture & Pipeline Workflow](docs/architecture_workflow.png)

```mermaid
flowchart LR
    A["Raw Subscription Data<br/>(IBM Telco CSV: 7,043 rows)"] --> B["Data Audit & Cleaning<br/>(src/data_loader.py)"]
    B --> C["Exploratory Data Analysis<br/>(src/eda.py)"]
    C --> D["Behavior Feature Pipeline<br/>(8 Features + Scale + OneHot)"]
    D --> E["Imbalance, Selection & PCA<br/>(SMOTE / Class Weights / MI / PCA)"]
    E --> F["5 ML Classifiers + MLflow<br/>(LR, DT, KNN, SVM, Gradient Boosting)"]
    F --> G["Champion Pipeline & Retention Playbook<br/>(models/final_churn_model.joblib + predict.py)"]
```

---

## 3. Libraries & Technology Stack

| Layer | Libraries / Tools Used |
| :--- | :--- |
| **Core Language** | `Python 3.12` |
| **Data Manipulation & EDA** | `Pandas`, `NumPy`, `Matplotlib`, `Seaborn` |
| **ML Pipeline & Algorithms** | `scikit-learn` (`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `SVC`, `GradientBoostingClassifier`, `PCA`, `SelectKBest`, `GridSearchCV`) |
| **Class Imbalance Mitigation** | `imbalanced-learn` (`SMOTE` inside CV training folds) & `class_weight='balanced'` |
| **Experiment Tracking & Persistence** | `MLflow` (`sqlite:///mlflow.db` + exported CSV history), `Joblib` |
| **Testing & Deliverables** | `pytest`, `Jupyter Notebook`, `python-pptx`, `Playwright` |
| **Optional Cloud Extension** | `Azure Machine Learning` Prediction Endpoint (future deployment target) |

---

## 4. Key Model Comparison Results (Held-Out Test Set, `N = 1,409`)

- **Final Champion Model:** `Decision Tree` (`Test F1 = 0.6348`, `Recall = 0.7995`, `Precision = 0.5264`, `Accuracy = 0.7559`, `ROC-AUC = 0.8346`, `Overfit Gap = +0.0173`)
- **Total MLflow Tracked Runs:** `26` runs across 4 stages (Baseline, Class Imbalance, Feature Selection & PCA, Hyperparameter Tuning).
- **Preprocessed Feature Space:** `34` dimensions (including 8 engineered customer-behavior features); `17` PCA components retain `95%` variance.

| Model | Precision | Recall | F1-Score | Accuracy | ROC-AUC | Overfit Gap (Train - Test) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decision Tree** **(Champion)** | 0.5264 | 0.7995 | **0.6348** | 0.7559 | 0.8346 | +0.0173 |
| **SVM** | 0.5341 | 0.7754 | **0.6325** | 0.7608 | 0.8331 | +0.0154 |
| **Logistic Regression** | 0.5085 | 0.7968 | **0.6208** | 0.7417 | 0.8442 | +0.0165 |
| **Gradient Boosting** | 0.5695 | 0.6791 | **0.6195** | 0.7786 | 0.8424 | +0.0486 |
| **KNN** | 0.4622 | 0.8503 | **0.5989** | 0.6977 | 0.8164 | +0.0338 |

### Top Retention Intelligence Findings
1. **Contract Commitment:** Month-to-month contracts exhibit `42.71%` churn compared to `2.83%` for two-year contracts.
2. **Early-Tenure Vulnerability:** Customers in their first 6 months (`tenure <= 6`) churn at `52.94%` vs `19.51%` for established customers.
3. **Protection & Payment Stickiness:** Lack of `OnlineSecurity` / `TechSupport` and manual `Electronic check` billing strongly elevate churn risk; AutoPay customers churn at `15.98%` vs `34.67%` for manual payers.

---

## 5. Repository Structure

```text
Customer-Churn-Prediction-Retention-/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml
├── data/
│   ├── raw/telco_customer_churn.csv
│   └── processed/telco_cleaned.csv
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   └── evaluate.py
├── notebooks/
│   └── Customer_Churn_Retention_Intelligence.ipynb
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── svm.joblib
│   ├── gradient_boosting.joblib
│   ├── final_churn_model.joblib
│   └── model_metadata.json
├── reports/
│   ├── EDA_Report.md
│   ├── Model_Comparison_Report.md
│   ├── mlflow_experiment_history.csv
│   └── figures/
├── docs/
│   └── architecture_workflow.png
├── presentation/
│   └── Customer_Churn_Presentation.pptx
├── infographic/
│   ├── DEPI_Churn_Project_Infographic.png
│   └── DEPI_Churn_Project_Infographic.pdf
├── scripts/
│   ├── build_notebook.py
│   └── generate_deliverables.py
├── tests/
│   └── test_pipeline.py
├── CONTRIBUTING.md
├── pytest.ini
├── run_pipeline.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## 6. How to Run the Project

```bash
# 1. Clone the repository
git clone https://github.com/Amalmohamed64/Customer-Churn-Prediction-Retention-.git
cd Customer-Churn-Prediction-Retention-

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full end-to-end pipeline (data cleaning, EDA, 5 models, local mlflow.db, reports)
python run_pipeline.py

# 4. Run live inference demo on sample customer profiles (or pass --input path/to/customers.csv)
python predict.py

# 5. Run automated quality and leakage tests
pytest tests/ -v

# 6. Launch the MLflow Tracking UI (uses local mlflow.db generated by run_pipeline.py;
#    portable experiment history is committed in reports/mlflow_experiment_history.csv)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 7. Team Members & Work Division

See [CONTRIBUTING.md](CONTRIBUTING.md) for the GitHub Flow branching rules, PR checklist, and onboarding commands.

| Team Member | Role | Modules & Branch | Detailed Responsibilities & Deliverables |
| :--- | :--- | :--- | :--- |
| **Amal Mohamed Abdelaleem** | Team Leader — Architecture, Pipeline Integration, MLflow & DevOps | `feat/pipeline-mlflow-ops`<br>run_pipeline.py, predict.py, src/config.py, tests/test_pipeline.py, .github/, CONTRIBUTING.md, README.md | - Designed end-to-end repository structure and pipeline orchestration (run_pipeline.py, predict.py)<br>- Configured MLflow experiment tracking (SQLite backend + portable CSV history) & champion model packaging<br>- Coordinated GitHub workflow, CI pipeline, automated pytest verification, and team documentation |
| **Amira Hassan Elshabrawy** | Data Engineering, Quality Audit & Exploratory Data Analysis | `feat/data-engineering-eda`<br>data/, src/data_loader.py, src/eda.py, reports/EDA_Report.md, reports/data_quality_audit.json, reports/eda_summary.json, reports/figures/01..04_*.png | - Acquired and audited the IBM Telco Customer Churn dataset (7,043 rows, 21 features)<br>- Resolved TotalCharges blank records, standardized redundant service labels, and verified zero missingness<br>- Built EDA visualizations (Matplotlib/Seaborn) and authored reports/EDA_Report.md |
| **Salma Ahmed Hussien** | Feature Engineering, Encoding, Scaling, MI Selection & PCA | `feat/feature-engineering-pca`<br>src/features.py, reports/feature_selection_ranking.csv, reports/pca_summary.json, reports/figures/05..07_*.png | - Engineered 8 customer-behavior features inside a leak-free scikit-learn transformer<br>- Built ColumnTransformer with StandardScaler and OneHotEncoder<br>- Executed Mutual Information feature selection and PCA variance retention experiments |
| **Sara Karam Saeed** | Model Training, Class Imbalance Mitigation & Hyperparameter Tuning | `feat/modeling-imbalance-tuning`<br>src/modeling.py, models/, reports/mlflow_experiment_history.csv | - Trained and compared Logistic Regression, Decision Tree, KNN, SVM, and Gradient Boosting<br>- Evaluated SMOTE inside CV folds and class_weight='balanced' to mitigate 26.5% churn imbalance<br>- Performed 5-fold StratifiedKFold GridSearchCV tuning across all 5 algorithms |
| **AbdElrahman Hossam Shaban** | Evaluation, Diagnostics, Retention Insights & Deliverables | `feat/evaluation-insights-deliverables`<br>src/evaluate.py, reports/Model_Comparison_Report.md, reports/evaluation_summary.json, reports/figures/08..14_*.png, notebooks/, presentation/, infographic/, scripts/ | - Evaluated Precision, Recall, F1-score, Accuracy, ROC-AUC, and Confusion Matrices<br>- Conducted Overfitting/Underfitting diagnostics and learning curve validation<br>- Extracted Permutation Importance churn drivers, Risk Tiers, Presentation (.pptx), and DEPI Infographic |

---

## 8. Project Deliverables Links

- **Team Collaboration & Branching Guide:** [CONTRIBUTING.md](CONTRIBUTING.md)

- **Executed Notebook:** [notebooks/Customer_Churn_Retention_Intelligence.ipynb](notebooks/Customer_Churn_Retention_Intelligence.ipynb)
- **EDA Report:** [reports/EDA_Report.md](reports/EDA_Report.md)
- **Model Comparison & Retention Report:** [reports/Model_Comparison_Report.md](reports/Model_Comparison_Report.md)
- **MLflow Experiment History:** [reports/mlflow_experiment_history.csv](reports/mlflow_experiment_history.csv)
- **Presentation Slides:** [presentation/Customer_Churn_Presentation.pptx](presentation/Customer_Churn_Presentation.pptx)
- **16:9 Project Infographic:** [infographic/DEPI_Churn_Project_Infographic.png](infographic/DEPI_Churn_Project_Infographic.png)
