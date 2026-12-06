"""Exploratory Data Analysis (EDA) visualizations and summary statistics."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import EDA_SUMMARY_PATH, FIGURES_DIR, PALETTE, TARGET_COL, ensure_directories
from src.features import CustomerBehaviorFeatureEngineer


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.family": "DejaVu Sans",
        }
    )


def run_eda(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Generate all EDA figures and compute exact cohort statistics."""
    ensure_directories()
    _configure_plot_style()

    df = clean_df.copy()
    df["ChurnLabel"] = df[TARGET_COL].map({0: "Retained (No)", 1: "Churned (Yes)"})

    # Add behavioral features strictly for exploratory visualization
    df_behav = CustomerBehaviorFeatureEngineer().transform(df.drop(columns=[TARGET_COL, "ChurnLabel"]))
    df_behav[TARGET_COL] = df[TARGET_COL].values
    df_behav["ChurnLabel"] = df["ChurnLabel"].values

    # 1. Target Class Imbalance
    counts = df[TARGET_COL].value_counts().sort_index()
    retained_n = int(counts.get(0, 0))
    churned_n = int(counts.get(1, 0))
    total_n = retained_n + churned_n

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = ["Retained (0)", "Churned (1)"]
    values = [retained_n, churned_n]
    colors = [PALETTE["green"], PALETTE["orange"]]

    bars = axes[0].bar(labels, values, color=colors, width=0.55, edgecolor="#1E293B", linewidth=0.8)
    for bar, val in zip(bars, values):
        pct = 100.0 * val / total_n
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + total_n * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#0F172A",
        )
    axes[0].set_ylim(0, max(values) * 1.18)
    axes[0].set_title("Customer Churn Count Distribution")
    axes[0].set_ylabel("Number of Customers")

    wedges, texts, autotexts = axes[1].pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.2f%%",
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2.5},
        textprops={"fontsize": 11, "fontweight": "bold"},
    )
    for at in autotexts:
        at.set_color("white")
    axes[1].set_title(f"Class Imbalance Ratio = {retained_n / churned_n:.2f} : 1")

    fig.suptitle(
        "Target Variable Analysis: Class Imbalance Profile (N = 7,043)",
        fontsize=15,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_target_class_imbalance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Numerical Distributions by Churn
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    palette_map = {"Retained (No)": PALETTE["green"], "Churned (Yes)": PALETTE["orange"]}

    for row_idx, col in enumerate(num_cols):
        sns.kdeplot(
            data=df,
            x=col,
            hue="ChurnLabel",
            fill=True,
            common_norm=False,
            alpha=0.35,
            linewidth=2,
            palette=palette_map,
            ax=axes[row_idx, 0],
        )
        axes[row_idx, 0].set_title(f"{col} Density by Churn Status")
        axes[row_idx, 0].set_xlabel(col)

        sns.boxplot(
            data=df,
            x="ChurnLabel",
            y=col,
            hue="ChurnLabel",
            palette=palette_map,
            legend=False,
            width=0.5,
            ax=axes[row_idx, 1],
        )
        axes[row_idx, 1].set_title(f"{col} Spread & Medians by Churn Status")
        axes[row_idx, 1].set_xlabel("")

    fig.suptitle(
        "Numerical Feature Distributions: Churned vs Retained Customers",
        fontsize=15,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_numerical_distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Categorical Churn Rates (2x3 Grid)
    cat_panels = [
        ("Contract", "Churn Rate by Contract Type"),
        ("InternetService", "Churn Rate by Internet Service"),
        ("PaymentMethod", "Churn Rate by Payment Method"),
        ("OnlineSecurity", "Churn Rate by Online Security"),
        ("TechSupport", "Churn Rate by Tech Support"),
        ("SeniorCitizen", "Churn Rate by Senior Citizen Status"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.ravel()
    categorical_stats: dict[str, dict[str, float]] = {}

    for ax, (col, title) in zip(axes_flat, cat_panels):
        rates = (df.groupby(col)[TARGET_COL].mean() * 100.0).sort_values(ascending=True)
        categorical_stats[col] = {str(k): round(float(v), 2) for k, v in rates.items()}

        bar_colors = [
            PALETTE["orange"] if v >= 35.0 else (PALETTE["cyan"] if v >= 20.0 else PALETTE["deep_blue"])
            for v in rates.values
        ]
        bars = ax.barh(rates.index.astype(str), rates.values, color=bar_colors, height=0.58)
        for bar, val in zip(bars, rates.values):
            ax.text(
                val + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                fontsize=10,
                fontweight="bold",
                color="#0F172A",
            )
        ax.set_xlim(0, max(rates.values) * 1.25)
        ax.set_title(title)
        ax.set_xlabel("Churn Rate (%)")

    fig.suptitle(
        "Key Categorical Cohort Churn Drivers (%)",
        fontsize=15,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_categorical_churn_rates.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Correlation Heatmap (Raw + Engineered Behavior Features + Target)
    corr_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "total_services",
        "protection_services",
        "streaming_services",
        "avg_monthly_spend",
        "charge_delta",
        "cost_per_service",
        "is_early_tenure",
        "is_autopay",
        TARGET_COL,
    ]
    corr_matrix = df_behav[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.8,
        vmax=0.8,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        "Correlation Matrix: Raw Features, Behavior Features & Customer Churn",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        pad=14,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Compute exact numeric cohort medians & means
    numerical_summary: dict[str, dict[str, float]] = {}
    for col in num_cols:
        retained_vals = df.loc[df[TARGET_COL] == 0, col]
        churned_vals = df.loc[df[TARGET_COL] == 1, col]
        numerical_summary[col] = {
            "overall_mean": round(float(df[col].mean()), 2),
            "overall_median": round(float(df[col].median()), 2),
            "retained_mean": round(float(retained_vals.mean()), 2),
            "retained_median": round(float(retained_vals.median()), 2),
            "churned_mean": round(float(churned_vals.mean()), 2),
            "churned_median": round(float(churned_vals.median()), 2),
        }

    target_corrs = (
        corr_matrix[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    eda_summary: dict[str, Any] = {
        "total_customers": total_n,
        "retained_count": retained_n,
        "churned_count": churned_n,
        "churn_rate_pct": round(100.0 * churned_n / total_n, 2),
        "imbalance_ratio": round(retained_n / churned_n, 2),
        "numerical_summary": numerical_summary,
        "categorical_churn_rates_pct": categorical_stats,
        "top_correlations_with_churn": {
            str(k): round(float(v), 4) for k, v in target_corrs.items()
        },
        "early_tenure_churn_rate_pct": round(
            float(df_behav.loc[df_behav["is_early_tenure"] == 1, TARGET_COL].mean() * 100.0), 2
        ),
        "established_tenure_churn_rate_pct": round(
            float(df_behav.loc[df_behav["is_early_tenure"] == 0, TARGET_COL].mean() * 100.0), 2
        ),
        "autopay_churn_rate_pct": round(
            float(df_behav.loc[df_behav["is_autopay"] == 1, TARGET_COL].mean() * 100.0), 2
        ),
        "manual_pay_churn_rate_pct": round(
            float(df_behav.loc[df_behav["is_autopay"] == 0, TARGET_COL].mean() * 100.0), 2
        ),
    }

    EDA_SUMMARY_PATH.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    return eda_summary
