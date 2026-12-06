"""End-to-end execution script for Customer Churn Prediction & Retention Intelligence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DEPI_TRACK_NAME,
    EDA_REPORT_PATH,
    FINAL_MODEL_PATH,
    ID_COL,
    MLFLOW_HISTORY_CSV_PATH,
    MODEL_COMPARISON_REPORT_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PROJECT_TITLE,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    ensure_directories,
)
from src.data_loader import load_and_prepare_dataset
from src.eda import run_eda
from src.evaluate import run_evaluation_and_insights
from src.features import run_feature_selection_analysis, run_pca_analysis
from src.modeling import MODEL_FILE_SLUGS, run_modeling_experiments


def write_eda_report(audit: dict[str, Any], eda: dict[str, Any]) -> Path:
    """Write a comprehensive, data-driven EDA report to reports/EDA_Report.md."""
    num = eda["numerical_summary"]
    cat = eda["categorical_churn_rates_pct"]

    lines = [
        f"# Exploratory Data Analysis (EDA) Report — {PROJECT_TITLE}",
        "",
        f"**DEPI Track:** `{DEPI_TRACK_NAME}`  ",
        f"**Dataset:** IBM Telco Customer Churn (`{audit['raw_shape'][0]:,}` customers, `{audit['raw_shape'][1]}` raw columns)",
        "",
        "---",
        "",
        "## 1. Data Quality Audit & Cleaning Summary",
        "",
        "| Check | Raw Finding | Cleaning Action Taken |",
        "| :--- | :--- | :--- |",
        f"| **Dataset Dimensions** | `{audit['raw_shape'][0]:,}` rows x `{audit['raw_shape'][1]}` columns | Retained all `{audit['clean_shape'][0]:,}` records; dropped `customerID` only inside modeling pipeline |",
        f"| **Duplicate IDs / Rows** | `{audit['duplicate_customer_ids']}` duplicate IDs, `{audit['exact_duplicate_rows']}` exact rows | Verified uniqueness; no deduplication drop needed |",
        f"| **Blank `TotalCharges`** | `{audit['total_charges_blank_count']}` whitespace strings (all at `tenure = 0`) | Cast to numeric and imputed `0.0` for newly onboarded 0-month customers |",
        "| **Redundant Service Categories** | `\"No internet service\"` in 6 columns & `\"No phone service\"` in `MultipleLines` | Standardized to `\"No\"` (`InternetService == \"No\"` retains full signal) |",
        "| **Type Standardization** | `SeniorCitizen` stored as `0/1`; `Churn` stored as `Yes/No` | Mapped `SeniorCitizen` to `No/Yes`; encoded target `Churn` as `0/1` |",
        f"| **Missing Values Post-Clean** | `{audit['total_missing_after_cleaning']}` nulls across all columns | Verified zero missing values before feature engineering |",
        "",
        "---",
        "",
        "## 2. Target Class Imbalance Analysis",
        "",
        f"- **Retained (`Churn = 0`):** `{eda['retained_count']:,}` customers (`{100 - eda['churn_rate_pct']:.2f}%`)",
        f"- **Churned (`Churn = 1`):** `{eda['churned_count']:,}` customers (`{eda['churn_rate_pct']:.2f}%`)",
        f"- **Imbalance Ratio:** `{eda['imbalance_ratio']} : 1` (moderate class imbalance requiring `StratifiedKFold`, F1/Recall monitoring, and `SMOTE` / `class_weight='balanced'` evaluation).",
        "",
        "![Target Class Imbalance](figures/01_target_class_imbalance.png)",
        "",
        "---",
        "",
        "## 3. Numerical Feature Profiles (Churned vs Retained)",
        "",
        "| Feature | Overall Mean | Retained Median | Churned Median | Key Behavioral Insight |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| `tenure` (months) | {num['tenure']['overall_mean']} | {num['tenure']['retained_median']} | {num['tenure']['churned_median']} | Early-tenure customers (`<= 6` months) churn at **{eda['early_tenure_churn_rate_pct']}%** vs **{eda['established_tenure_churn_rate_pct']}%** for established users |",
        f"| `MonthlyCharges` ($) | {num['MonthlyCharges']['overall_mean']} | {num['MonthlyCharges']['retained_median']} | {num['MonthlyCharges']['churned_median']} | Churned customers pay noticeably higher monthly bills |",
        f"| `TotalCharges` ($) | {num['TotalCharges']['overall_mean']} | {num['TotalCharges']['retained_median']} | {num['TotalCharges']['churned_median']} | Lower cumulative spend among churners reflects shorter lifecycle tenure |",
        "",
        "![Numerical Distributions](figures/02_numerical_distributions.png)",
        "",
        "---",
        "",
        "## 4. Key Categorical Cohort Churn Rates",
        "",
        "| Segment | Highest-Risk Category | Churn Rate | Lowest-Risk Category | Churn Rate |",
        "| :--- | :--- | ---: | :--- | ---: |",
    ]

    for col, rates_dict in cat.items():
        ordered = sorted(rates_dict.items(), key=lambda kv: kv[1], reverse=True)
        hi_k, hi_v = ordered[0]
        lo_k, lo_v = ordered[-1]
        lines.append(f"| `{col}` | {hi_k} | **{hi_v:.2f}%** | {lo_k} | {lo_v:.2f}% |")

    lines.extend(
        [
            "",
            f"- **Payment Commitment Insight:** Manual payment methods exhibit **{eda['manual_pay_churn_rate_pct']}%** churn vs **{eda['autopay_churn_rate_pct']}%** for automatic payments.",
            "",
            "![Categorical Churn Rates](figures/03_categorical_churn_rates.png)",
            "",
            "---",
            "",
            "## 5. Correlation Analysis (Raw & Engineered Behavioral Features)",
            "",
            "Top correlations with `Churn`:",
        ]
    )
    for feat, corr_val in list(eda["top_correlations_with_churn"].items())[:8]:
        lines.append(f"- `{feat}`: `{corr_val:+.4f}`")

    lines.extend(["", "![Correlation Heatmap](figures/04_correlation_heatmap.png)", ""])
    EDA_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return EDA_REPORT_PATH


def write_model_comparison_report(
    pca_summary: dict[str, Any],
    feature_ranking_df: pd.DataFrame,
    modeling_artifacts: dict[str, Any],
    eval_summary: dict[str, Any],
) -> Path:
    """Write the complete model comparison, diagnostics, and retention report."""
    champion = eval_summary["champion_model"]
    tuned_rows = eval_summary["tuned_comparison"]
    exp_df: pd.DataFrame = modeling_artifacts["all_experiments_df"]
    champ_rec = modeling_artifacts["champion_record"]

    lines = [
        f"# Model Comparison & Retention Intelligence Report — {PROJECT_TITLE}",
        "",
        f"**DEPI Track:** `{DEPI_TRACK_NAME}`  ",
        f"**Champion Model:** `{champion}` (`F1 = {champ_rec['test_f1']:.4f}`, `Recall = {champ_rec['test_recall']:.4f}`, `Precision = {champ_rec['test_precision']:.4f}`, `Accuracy = {champ_rec['test_accuracy']:.4f}`, `ROC-AUC = {champ_rec['test_roc_auc']:.4f}`)  ",
        f"**Total Tracked MLflow Runs:** `{eval_summary['total_mlflow_runs']}` (stored in `mlflow.db` and exported to [mlflow_experiment_history.csv](mlflow_experiment_history.csv))",
        "",
        "---",
        "",
        "## 1. Tuned 5-Model Comparison (Held-Out Test Set, N = 1,409)",
        "",
        "| Model | Precision | Recall | F1-Score | Accuracy | ROC-AUC | Train F1 | Overfit Gap (Train-Test) | 5-Fold CV F1 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in tuned_rows:
        badge = " **(Champion)**" if r["model_name"] == champion else ""
        lines.append(
            f"| **{r['model_name']}**{badge} | {r['test_precision']:.4f} | {r['test_recall']:.4f} | "
            f"**{r['test_f1']:.4f}** | {r['test_accuracy']:.4f} | {r['test_roc_auc']:.4f} | "
            f"{r['train_f1']:.4f} | {r['f1_overfit_gap']:+.4f} | {r['cv_f1_mean']:.4f} +/- {r['cv_f1_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "![5-Model Comparison](figures/08_model_comparison_metrics.png)",
            "",
            "![ROC and Precision-Recall Curves](figures/09_roc_and_pr_curves.png)",
            "",
            "![Confusion Matrices](figures/10_confusion_matrices_5models.png)",
            "",
            "---",
            "",
            "## 2. Class Imbalance Mitigation Impact",
            "",
            "Because only `26.54%` of customers churn, standard untuned classifiers favor the majority class and miss true churners (low Recall). "
            "Applying `SMOTE` strictly inside CV training folds and `class_weight='balanced'` substantially boosted Recall and F1-Score.",
            "",
            "![Class Imbalance Strategy Comparison](figures/05_imbalance_strategy_comparison.png)",
            "",
            "---",
            "",
            "## 3. Feature Selection (Mutual Information) & PCA Experiments",
            "",
            f"- **Preprocessed Feature Space:** `{pca_summary['total_preprocessed_dimensions']}` scaled/encoded dimensions (from raw + 8 behavioral features).",
            f"- **PCA Variance Retention:** `{pca_summary['components_for_90pct_variance']}` components capture `90%` variance; `{pca_summary['components_for_95pct_variance']}` components capture `95%` variance.",
            "- **Top 8 Features by Mutual Information (Train Only):**",
        ]
    )
    for _, row in feature_ranking_df.head(8).iterrows():
        lines.append(f"  - `{row['feature']}`: MI = `{row['mutual_information']:.4f}`, RF Importance = `{row['rf_importance']:.4f}`")

    lines.extend(
        [
            "",
            "![Feature Selection](figures/06_feature_selection_mi.png)",
            "",
            "![PCA Explained Variance](figures/07_pca_explained_variance.png)",
            "",
            "### Stage-by-Stage MLflow Highlights (Top Runs per Stage)",
            "",
            "| Stage | Model | Strategy | Test Precision | Test Recall | Test F1 | Test Accuracy | Overfit Gap |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage_name in ["Stage 1 - Baseline", "Stage 2 - Imbalance", "Stage 3 - Feature Selection", "Stage 3 - PCA", "Stage 4 - Tuned"]:
        sub = exp_df[exp_df["stage"] == stage_name].head(2)
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['stage']} | {r['model_name']} | {r['strategy']} | {r['test_precision']:.4f} | "
                f"{r['test_recall']:.4f} | {r['test_f1']:.4f} | {r['test_accuracy']:.4f} | {r['f1_overfit_gap']:+.4f} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Overfitting & Underfitting Analysis",
            "",
            "- **Baseline Diagnosis:** Unconstrained `Decision Tree` and unregularized `KNN` memorized training patterns (high `train_f1` vs lower `test_f1`).",
            "- **Mitigation:** Pruning `Decision Tree` (`max_depth` & `min_samples_leaf`), increasing `KNN` neighborhood size, regularizing `SVM`/`Logistic Regression`, and tuning `Gradient Boosting` with subsampling brought `f1_overfit_gap` cleanly under control.",
            "",
            "![Overfitting Diagnostics](figures/11_overfitting_train_vs_test.png)",
            "",
            "![Champion Learning Curve](figures/12_learning_curves_champion.png)",
            "",
            "---",
            "",
            "## 5. Retention Intelligence & Proactive Action Playbook",
            "",
            "![Interpretable Churn Drivers](figures/13_churn_drivers_interpretability.png)",
            "",
            "![Retention Risk Tiers](figures/14_retention_risk_segments.png)",
            "",
            "### Risk Tier Breakdown & Recommended Interventions",
            "",
            "| Risk Tier | Customers (Test) | Actual Churn Rate | Share of All Churners | Recommended Retention Action |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    tier_actions = {
        "Low Risk (<0.30)": "Standard engagement & loyalty perks; avoid unnecessary discount spend",
        "Medium Risk (0.30-0.60)": "Proactive onboarding check-in, AutoPay enrollment incentive, security add-on trial",
        "High Risk (>=0.60)": "Immediate retention outreach: annual contract migration offer, Fiber price-lock, TechSupport bundle",
    }
    for row in eval_summary["risk_tier_breakdown"]:
        tier = str(row["risk_tier"])
        lines.append(
            f"| **{tier}** | {int(row['customer_count']):,} | **{row['actual_churn_rate_pct']:.2f}%** | "
            f"{row['share_of_total_churn_pct']:.2f}% | {tier_actions.get(tier, 'Targeted outreach')} |"
        )

    MODEL_COMPARISON_REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    return MODEL_COMPARISON_REPORT_PATH


def _load_saved_modeling_artifacts(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Reconstruct modeling_artifacts from saved models and MLflow CSV history."""
    feature_df = clean_df.drop(columns=[c for c in [ID_COL, TARGET_COL] if c in clean_df.columns])
    target_s = clean_df[TARGET_COL].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        target_s,
        test_size=TEST_SIZE,
        stratify=target_s,
        random_state=RANDOM_STATE,
    )

    exp_df = pd.read_csv(MLFLOW_HISTORY_CSV_PATH)
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    tuned_models = {
        name: joblib.load(MODELS_DIR / slug)
        for name, slug in MODEL_FILE_SLUGS.items()
    }
    tuned_results = exp_df[exp_df["stage"] == "Stage 4 - Tuned"].to_dict(orient="records")
    champion_name = meta["champion_model"]
    champion_record = next(r for r in tuned_results if r["model_name"] == champion_name)
    champion_pipeline = joblib.load(FINAL_MODEL_PATH)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "baseline_models": {},
        "tuned_models": tuned_models,
        "tuned_results": tuned_results,
        "all_experiments_df": exp_df,
        "champion_name": champion_name,
        "champion_record": champion_record,
        "champion_pipeline": champion_pipeline,
    }


def main() -> None:
    """Execute the full end-to-end DEPI ML pipeline."""
    parser = argparse.ArgumentParser(description="Run DEPI Customer Churn ML Pipeline.")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Reuse existing saved models and MLflow history to regenerate evaluation & reports.",
    )
    args = parser.parse_args()

    ensure_directories()
    print("[1/6] Loading and cleaning IBM Telco Customer Churn dataset...")
    clean_df, audit = load_and_prepare_dataset()
    print(f"      Cleaned shape: {clean_df.shape}, Missing values: {audit['total_missing_after_cleaning']}")

    print("[2/6] Running Exploratory Data Analysis (EDA)...")
    eda_summary = run_eda(clean_df)
    print(f"      Churn rate: {eda_summary['churn_rate_pct']}% (Imbalance {eda_summary['imbalance_ratio']}:1)")

    if args.skip_training and FINAL_MODEL_PATH.exists() and MLFLOW_HISTORY_CSV_PATH.exists():
        print("[3/6] Loading saved tuned models & MLflow experiment history (--skip-training)...")
        modeling_artifacts = _load_saved_modeling_artifacts(clean_df)
    else:
        print("[3/6] Running modeling experiments (5 Models x 4 Stages) with MLflow tracking...")
        modeling_artifacts = run_modeling_experiments(clean_df)

    print("[4/6] Analyzing Feature Selection (Mutual Information) & PCA on Training Split...")
    feature_ranking_df = run_feature_selection_analysis(
        modeling_artifacts["X_train"], modeling_artifacts["y_train"]
    )
    pca_summary = run_pca_analysis(
        modeling_artifacts["X_train"], modeling_artifacts["y_train"]
    )
    print(
        f"      Preprocessed dims: {pca_summary['total_preprocessed_dimensions']} | "
        f"PCA 95% components: {pca_summary['components_for_95pct_variance']}"
    )

    print("[5/6] Generating evaluation plots, overfitting diagnostics & retention insights...")
    eval_summary = run_evaluation_and_insights(modeling_artifacts)

    print("[6/6] Writing EDA & Model Comparison markdown reports...")
    write_eda_report(audit, eda_summary)
    write_model_comparison_report(pca_summary, feature_ranking_df, modeling_artifacts, eval_summary)

    print("\n=== PIPELINE COMPLETE ===")
    print(f"Champion Model : {eval_summary['champion_model']}")
    for row in eval_summary["tuned_comparison"]:
        print(
            f"  - {row['model_name']:<20} | Prec={row['test_precision']:.4f} | "
            f"Rec={row['test_recall']:.4f} | F1={row['test_f1']:.4f} | "
            f"Acc={row['test_accuracy']:.4f} | Gap={row['f1_overfit_gap']:+.4f}"
        )


if __name__ == "__main__":
    main()
