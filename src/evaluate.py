"""Model evaluation visualizations, overfitting diagnostics, and retention intelligence."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
    EVALUATION_SUMMARY_PATH,
    FIGURES_DIR,
    PALETTE,
    RANDOM_STATE,
    ensure_directories,
)
from src.features import build_preprocessor, get_transformed_feature_names


def run_evaluation_and_insights(modeling_artifacts: dict[str, Any]) -> dict[str, Any]:
    """Generate all evaluation, overfitting, learning curve, and interpretability plots."""
    ensure_directories()

    X_train: pd.DataFrame = modeling_artifacts["X_train"]
    X_test: pd.DataFrame = modeling_artifacts["X_test"]
    y_train: pd.Series = modeling_artifacts["y_train"]
    y_test: pd.Series = modeling_artifacts["y_test"]
    baseline_models: dict[str, Any] = modeling_artifacts["baseline_models"]
    tuned_models: dict[str, Any] = modeling_artifacts["tuned_models"]
    tuned_results: list[dict[str, Any]] = modeling_artifacts["tuned_results"]
    all_experiments_df: pd.DataFrame = modeling_artifacts["all_experiments_df"]
    champion_name: str = modeling_artifacts["champion_name"]
    champion_pipeline: Any = modeling_artifacts["champion_pipeline"]

    tuned_df = pd.DataFrame(tuned_results).sort_values("test_f1", ascending=False, ignore_index=True)

    # ------------------------------------------------------------------
    # 1. 5-Model Comparison Bar Chart (Precision, Recall, F1, Accuracy)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6.2))
    metrics_to_plot = [
        ("test_precision", "Precision", PALETTE["primary_blue"]),
        ("test_recall", "Recall", PALETTE["orange"]),
        ("test_f1", "F1-Score", PALETTE["purple"]),
        ("test_accuracy", "Accuracy", PALETTE["green"]),
    ]
    x = np.arange(len(tuned_df))
    width = 0.19

    for idx, (col, label, color) in enumerate(metrics_to_plot):
        vals = tuned_df[col].values
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(tuned_df["model_name"], fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title(
        f"5-Model Tuned Comparison on Held-Out Test Set (Champion: {champion_name})",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        pad=12,
    )
    ax.legend(loc="upper right", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_model_comparison_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. ROC & Precision-Recall Curves (All 5 Tuned Models)
    # ------------------------------------------------------------------
    model_colors = {
        "Logistic Regression": PALETTE["primary_blue"],
        "Decision Tree": PALETTE["orange"],
        "KNN": PALETTE["cyan"],
        "SVM": PALETTE["purple"],
        "Gradient Boosting": PALETTE["green"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for name in tuned_df["model_name"]:
        est = tuned_models[name]
        y_prob = est.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        axes[0].plot(
            fpr, tpr, color=model_colors[name], linewidth=2.2, label=f"{name} (AUC = {auc_val:.3f})"
        )
        axes[1].plot(
            rec, prec, color=model_colors[name], linewidth=2.2, label=f"{name} (AP = {ap_val:.3f})"
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves (Test Set)")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curves (Test Set)")
    axes[1].legend(loc="lower left", fontsize=9)

    fig.suptitle(
        "Discrimination Curves Across All 5 Tuned Classifiers",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_roc_and_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Confusion Matrices for All 5 Tuned Models
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, name in zip(axes, tuned_df["model_name"]):
        est = tuned_models[name]
        y_pred = est.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: Stay", "Pred: Churn"],
            yticklabels=["True: Stay", "True: Churn"],
            annot_kws={"size": 11, "weight": "bold"},
            ax=ax,
        )
        row_rec = tuned_df[tuned_df["model_name"] == name].iloc[0]
        ax.set_title(f"{name}\nF1={row_rec['test_f1']:.3f} | Rec={row_rec['test_recall']:.3f}", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Confusion Matrices on Held-Out Test Set (N = 1,409)",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_confusion_matrices_5models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Overfitting / Underfitting Diagnostics:
    #    (A) Baseline vs Tuned Train-Test F1 Gap + (B) Decision Tree Depth Curve
    # ------------------------------------------------------------------
    base_df = all_experiments_df[all_experiments_df["stage"] == "Stage 1 - Baseline"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    model_order = list(tuned_df["model_name"])
    y_pos = np.arange(len(model_order))
    base_train_f1 = [float(base_df.loc[base_df["model_name"] == m, "train_f1"].iloc[0]) for m in model_order]
    base_test_f1 = [float(base_df.loc[base_df["model_name"] == m, "test_f1"].iloc[0]) for m in model_order]
    tuned_train_f1 = [float(tuned_df.loc[tuned_df["model_name"] == m, "train_f1"].iloc[0]) for m in model_order]
    tuned_test_f1 = [float(tuned_df.loc[tuned_df["model_name"] == m, "test_f1"].iloc[0]) for m in model_order]

    w = 0.19
    axes[0].bar(y_pos - 1.5 * w, base_train_f1, width=w, label="Baseline Train F1", color="#94A3B8")
    axes[0].bar(y_pos - 0.5 * w, base_test_f1, width=w, label="Baseline Test F1", color="#475569")
    axes[0].bar(y_pos + 0.5 * w, tuned_train_f1, width=w, label="Tuned Train F1", color=PALETTE["cyan"])
    axes[0].bar(y_pos + 1.5 * w, tuned_test_f1, width=w, label="Tuned Test F1", color=PALETTE["deep_blue"])
    axes[0].set_xticks(y_pos)
    axes[0].set_xticklabels(model_order, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("F1-Score")
    axes[0].set_title("Overfitting Reduction: Baseline vs Tuned (Train vs Test F1)")
    axes[0].legend(loc="upper right", fontsize=8.5, ncol=2)

    depths = [1, 2, 3, 4, 5, 6, 8, 10, 14, 20]
    dt_train_curve, dt_test_curve = [], []
    for d in depths:
        dt_pipe = Pipeline([
            ("prep", build_preprocessor()),
            ("clf", DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=RANDOM_STATE)),
        ])
        dt_pipe.fit(X_train, y_train)
        dt_train_curve.append(f1_score(y_train, dt_pipe.predict(X_train)))
        dt_test_curve.append(f1_score(y_test, dt_pipe.predict(X_test)))

    axes[1].plot(depths, dt_train_curve, marker="o", linewidth=2.2, color=PALETTE["orange"], label="Train F1")
    axes[1].plot(depths, dt_test_curve, marker="s", linewidth=2.2, color=PALETTE["deep_blue"], label="Test F1")
    axes[1].axvspan(1, 3, color="#FEF3C7", alpha=0.5, label="Underfitting Zone")
    axes[1].axvspan(10, 20, color="#FEE2E2", alpha=0.45, label="Overfitting Zone")
    axes[1].set_xlabel("Decision Tree max_depth")
    axes[1].set_ylabel("F1-Score")
    axes[1].set_title("Bias-Variance Tradeoff Curve (Decision Tree Depth)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Overfitting & Underfitting Diagnostics Across Model Complexity",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "11_overfitting_train_vs_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Learning Curve for Final Champion Model
    # ------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    train_sizes, train_scores, val_scores = learning_curve(
        champion_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 6),
        n_jobs=1,
    )
    tr_mean, tr_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    va_mean, va_std = val_scores.mean(axis=1), val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(train_sizes, tr_mean, "o-", color=PALETTE["cyan"], linewidth=2.2, label="Training F1 (5-Fold CV)")
    ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15, color=PALETTE["cyan"])
    ax.plot(train_sizes, va_mean, "s-", color=PALETTE["deep_blue"], linewidth=2.2, label="Validation F1 (5-Fold CV)")
    ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, alpha=0.15, color=PALETTE["deep_blue"])
    ax.set_xlabel("Training Set Size (Customers)")
    ax.set_ylabel("F1-Score")
    ax.set_ylim(0.4, 0.85)
    ax.set_title(
        f"Learning Curve — Final Champion Model ({champion_name})",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["deep_blue"],
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "12_learning_curves_champion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Interpretability: Permutation Importance + LR Directional Drivers
    # ------------------------------------------------------------------
    perm = permutation_importance(
        champion_pipeline,
        X_test,
        y_test,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring="f1",
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)

    # Extract directional coefficients from tuned Logistic Regression
    lr_pipe = tuned_models["Logistic Regression"]
    lr_feat_names = get_transformed_feature_names(lr_pipe)
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    coef_df = pd.DataFrame({"feature": lr_feat_names, "coef": lr_coefs})
    top_risk = coef_df.sort_values("coef", ascending=False).head(7)
    top_retain = coef_df.sort_values("coef", ascending=True).head(7)
    drivers_dir_df = pd.concat([top_retain, top_risk]).sort_values("coef")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    top_perm = perm_df.head(14).iloc[::-1]
    axes[0].barh(top_perm["feature"], top_perm["importance_mean"], xerr=top_perm["importance_std"], color=PALETTE["primary_blue"], height=0.65)
    axes[0].set_title(f"Top Churn Predictors via Permutation Importance\n({champion_name} on Test Set)")
    axes[0].set_xlabel("Mean Decrease in F1-Score when Permuted")

    dir_colors = [PALETTE["orange"] if c > 0 else PALETTE["green"] for c in drivers_dir_df["coef"]]
    axes[1].barh(drivers_dir_df["feature"], drivers_dir_df["coef"], color=dir_colors, height=0.65)
    axes[1].axvline(0, color="#0F172A", linewidth=1.0)
    axes[1].set_title("Directional Churn Drivers (Logistic Regression Log-Odds)\nOrange = Increases Churn Risk | Green = Increases Retention")
    axes[1].set_xlabel("Standardized Log-Odds Coefficient")

    fig.suptitle(
        "Retention Intelligence: Interpretable Drivers of Customer Churn",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "13_churn_drivers_interpretability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 7. Proactive Retention Risk Tiers on Test Set
    # ------------------------------------------------------------------
    y_prob_test = champion_pipeline.predict_proba(X_test)[:, 1]
    risk_df = pd.DataFrame({"prob": y_prob_test, "actual_churn": y_test.values})
    risk_df["risk_tier"] = pd.cut(
        risk_df["prob"],
        bins=[-0.01, 0.30, 0.60, 1.01],
        labels=["Low Risk (<0.30)", "Medium Risk (0.30-0.60)", "High Risk (>=0.60)"],
    )
    tier_stats = (
        risk_df.groupby("risk_tier", observed=False)
        .agg(
            customer_count=("actual_churn", "count"),
            actual_churners=("actual_churn", "sum"),
            actual_churn_rate_pct=("actual_churn", lambda s: round(100.0 * s.mean(), 2)),
        )
        .reset_index()
    )
    total_test_churners = int(risk_df["actual_churn"].sum())
    tier_stats["share_of_total_churn_pct"] = (
        100.0 * tier_stats["actual_churners"] / max(total_test_churners, 1)
    ).round(2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    tier_colors = [PALETTE["green"], PALETTE["cyan"], PALETTE["orange"]]
    bars0 = axes[0].bar(tier_stats["risk_tier"].astype(str), tier_stats["customer_count"], color=tier_colors, width=0.55)
    for bar, v in zip(bars0, tier_stats["customer_count"]):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 15, f"{int(v):,}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(tier_stats["customer_count"]) * 1.18)
    axes[0].set_title("Test Customers by Predicted Risk Tier")
    axes[0].set_ylabel("Customer Count")

    bars1 = axes[1].bar(tier_stats["risk_tier"].astype(str), tier_stats["actual_churn_rate_pct"], color=tier_colors, width=0.55)
    for bar, v, share in zip(bars1, tier_stats["actual_churn_rate_pct"], tier_stats["share_of_total_churn_pct"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            v + 1.8,
            f"{v:.1f}% churn\n({share:.1f}% of churners)",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Actual Churn Rate & Capture Share per Tier")
    axes[1].set_ylabel("Actual Churn Rate (%)")

    fig.suptitle(
        f"Retention Targeting Matrix Using {champion_name} Risk Scores",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "14_retention_risk_segments.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    eval_summary = {
        "champion_model": champion_name,
        "tuned_comparison": tuned_df[
            [
                "model_name",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_accuracy",
                "test_roc_auc",
                "train_f1",
                "f1_overfit_gap",
                "cv_f1_mean",
                "cv_f1_std",
            ]
        ].to_dict(orient="records"),
        "top_permutation_drivers": perm_df.head(10).round(4).to_dict(orient="records"),
        "top_risk_increasers": top_risk.round(4).to_dict(orient="records"),
        "top_retention_anchors": top_retain.round(4).to_dict(orient="records"),
        "risk_tier_breakdown": tier_stats.to_dict(orient="records"),
        "total_mlflow_runs": int(len(all_experiments_df)),
    }
    EVALUATION_SUMMARY_PATH.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    return eval_summary
