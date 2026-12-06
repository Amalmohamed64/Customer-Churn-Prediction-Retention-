"""Generate a clean, executable Jupyter Notebook covering the full DEPI Capstone workflow."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def create_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# Customer Churn Prediction & Retention Intelligence Platform\n"
            "**DEPI Capstone Project — Track: `Microsoft Azure Machine Learning`**\n\n"
            "## Problem Statement & Objective\n"
            "A subscription-based company wants to identify customers who are at high risk of churning "
            "so its retention team can prioritize proactive interventions. This notebook executes the complete "
            "end-to-end classification workflow:\n"
            "1. **Data Quality Audit & Cleaning**\n"
            "2. **Exploratory Data Analysis (EDA)** using `Pandas`, `Matplotlib`, and `Seaborn`\n"
            "3. **Customer-Behavior Feature Engineering**, Categorical Encoding & Numerical Scaling\n"
            "4. **Class Imbalance Mitigation (`SMOTE` / Class Weights)**, **Feature Selection (`Mutual Information`)** & **`PCA` Analysis**\n"
            "5. **5-Model Comparison & Hyperparameter Tuning** (`Logistic Regression`, `Decision Tree`, `KNN`, `SVM`, `Gradient Boosting`)\n"
            "6. **Overfitting/Underfitting Diagnostics**, **MLflow Experiment History** & **Retention Intelligence**"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "import json\n"
            "import joblib\n"
            "import pandas as pd\n"
            "from IPython.display import display, Image\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
            "if str(PROJECT_ROOT) not in sys.path:\n"
            "    sys.path.insert(0, str(PROJECT_ROOT))\n\n"
            "from src.config import CLEAN_DATA_PATH, QUALITY_AUDIT_PATH, EDA_SUMMARY_PATH, FEATURE_RANKING_PATH, PCA_SUMMARY_PATH, EVALUATION_SUMMARY_PATH, MLFLOW_HISTORY_CSV_PATH, FIGURES_DIR, FINAL_MODEL_PATH\n"
            "from predict import get_sample_customers, score_customers\n"
            "print('Project Root:', PROJECT_ROOT)"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Data Loading, Audit & Cleaning\n"
            "Inspecting raw vs cleaned dataset metrics (`TotalCharges` blank strings imputed at `tenure == 0`, "
            "redundant service categories standardized, and `Churn` encoded as binary `0/1`)."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "audit = json.loads(QUALITY_AUDIT_PATH.read_text(encoding='utf-8'))\n"
            "clean_df = pd.read_csv(CLEAN_DATA_PATH)\n"
            "print('Raw Shape:', audit['raw_shape'], '| Clean Shape:', audit['clean_shape'])\n"
            "print('Blank TotalCharges Fixed:', audit['total_charges_blank_count'], '| Post-Clean Nulls:', audit['total_missing_after_cleaning'])\n"
            "print('Target Distribution:', audit['target_distribution'])\n"
            "display(clean_df.head())"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 2. Exploratory Data Analysis (EDA)\n"
            "Visualizing target class imbalance (`73.46%` Retained vs `26.54%` Churned), numerical feature spreads, "
            "high-risk categorical cohorts, and feature correlations."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "for fig_name in [\n"
            "    '01_target_class_imbalance.png',\n"
            "    '02_numerical_distributions.png',\n"
            "    '03_categorical_churn_rates.png',\n"
            "    '04_correlation_heatmap.png',\n"
            "]:\n"
            "    display(Image(filename=str(FIGURES_DIR / fig_name)))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 3. Customer-Behavior Feature Engineering, Imbalance, Feature Selection & PCA\n"
            "All transformations (`CustomerBehaviorFeatureEngineer`, `StandardScaler`, `OneHotEncoder`, `SelectKBest`, `PCA`, and `SMOTE`) "
            "are encapsulated inside `Pipeline` / `imblearn.pipeline.Pipeline` to guarantee **zero data leakage**."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "ranking_df = pd.read_csv(FEATURE_RANKING_PATH)\n"
            "pca_summary = json.loads(PCA_SUMMARY_PATH.read_text(encoding='utf-8'))\n"
            "print('PCA Summary:', pca_summary)\n"
            "display(ranking_df.head(12))\n"
            "for fig_name in [\n"
            "    '05_imbalance_strategy_comparison.png',\n"
            "    '06_feature_selection_mi.png',\n"
            "    '07_pca_explained_variance.png',\n"
            "]:\n"
            "    display(Image(filename=str(FIGURES_DIR / fig_name)))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. 5-Model Comparison, Overfitting Diagnostics & MLflow Experiment History\n"
            "Comparing `Logistic Regression`, `Decision Tree`, `KNN`, `SVM`, and `Gradient Boosting` across `Precision`, `Recall`, `F1-Score`, and `Accuracy`."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "eval_summary = json.loads(EVALUATION_SUMMARY_PATH.read_text(encoding='utf-8'))\n"
            "print('Champion Model:', eval_summary['champion_model'])\n"
            "tuned_df = pd.DataFrame(eval_summary['tuned_comparison'])\n"
            "display(tuned_df)\n\n"
            "mlflow_hist = pd.read_csv(MLFLOW_HISTORY_CSV_PATH)\n"
            "print(f'Total MLflow Tracked Runs: {len(mlflow_hist)}')\n"
            "display(mlflow_hist[['stage', 'model_name', 'strategy', 'test_precision', 'test_recall', 'test_f1', 'test_accuracy', 'f1_overfit_gap']].head(15))"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "for fig_name in [\n"
            "    '08_model_comparison_metrics.png',\n"
            "    '09_roc_and_pr_curves.png',\n"
            "    '10_confusion_matrices_5models.png',\n"
            "    '11_overfitting_train_vs_test.png',\n"
            "    '12_learning_curves_champion.png',\n"
            "]:\n"
            "    display(Image(filename=str(FIGURES_DIR / fig_name)))"
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Retention Intelligence, Risk Tiers & Live Inference Demo\n"
            "Interpreting top churn drivers via Permutation Importance & Directional Log-Odds, segmenting customers into Risk Tiers, and scoring sample customer profiles."
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "for fig_name in [\n"
            "    '13_churn_drivers_interpretability.png',\n"
            "    '14_retention_risk_segments.png',\n"
            "]:\n"
            "    display(Image(filename=str(FIGURES_DIR / fig_name)))\n\n"
            "sample_customers = get_sample_customers()\n"
            "predictions = score_customers(sample_customers, model_path=FINAL_MODEL_PATH)\n"
            "display(predictions)"
        )
    )

    nb["cells"] = cells
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "Customer_Churn_Retention_Intelligence.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    print(f"Generated notebook at {out_path}")
    return out_path


if __name__ == "__main__":
    create_notebook()
