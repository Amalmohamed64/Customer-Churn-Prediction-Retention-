"""Customer-behavior feature engineering, preprocessing pipeline, feature selection & PCA."""

from __future__ import annotations

import json
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_RANKING_PATH,
    FIGURES_DIR,
    ID_COL,
    NUMERICAL_FEATURES,
    PALETTE,
    PCA_SUMMARY_PATH,
    PROTECTION_SERVICE_COLS,
    RANDOM_STATE,
    SERVICE_COUNT_COLS,
    STREAMING_SERVICE_COLS,
    ensure_directories,
)


class CustomerBehaviorFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive 8 domain-specific customer behavior features with zero target leakage."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CustomerBehaviorFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if ID_COL in df.columns:
            df = df.drop(columns=[ID_COL])

        # Ensure consistent service standardization even on unseen raw-like inputs
        for col in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]:
            if col in df.columns:
                df[col] = df[col].replace({"No internet service": "No"})
        if "MultipleLines" in df.columns:
            df["MultipleLines"] = df["MultipleLines"].replace({"No phone service": "No"})

        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(float)
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).astype(float)
        df["TotalCharges"] = (
            pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
            .fillna(0.0)
            .astype(float)
        )

        # 1. Total active add-on & core services count (0 - 8)
        df["total_services"] = (df[SERVICE_COUNT_COLS] == "Yes").sum(axis=1).astype(float)

        # 2. Security & support stickiness count (0 - 4)
        df["protection_services"] = (df[PROTECTION_SERVICE_COLS] == "Yes").sum(axis=1).astype(float)

        # 3. Entertainment streaming bundle count (0 - 2)
        df["streaming_services"] = (df[STREAMING_SERVICE_COLS] == "Yes").sum(axis=1).astype(float)

        # 4. Historical average monthly spend
        df["avg_monthly_spend"] = np.where(
            df["tenure"] > 0,
            df["TotalCharges"] / np.maximum(df["tenure"], 1.0),
            df["MonthlyCharges"],
        )

        # 5. Price-shock signal: current bill minus historical monthly average
        df["charge_delta"] = df["MonthlyCharges"] - df["avg_monthly_spend"]

        # 6. Monthly cost per subscribed service
        df["cost_per_service"] = df["MonthlyCharges"] / np.maximum(df["total_services"], 1.0)

        # 7. Early-lifecycle vulnerability flag (first 6 months)
        df["is_early_tenure"] = (df["tenure"] <= 6).astype(float)

        # 8. Automatic payment commitment flag
        df["is_autopay"] = (
            df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(float)
        )

        return df


def build_column_transformer() -> ColumnTransformer:
    """Build ColumnTransformer for scaling numericals and one-hot encoding categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="if_binary", sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_preprocessor_steps() -> list[tuple[str, Any]]:
    """Return flat preprocessing steps compatible with both sklearn and imblearn Pipelines."""
    return [
        ("behavior_features", CustomerBehaviorFeatureEngineer()),
        ("column_prep", build_column_transformer()),
    ]


def build_preprocessor() -> Pipeline:
    """Build leak-free sklearn preprocessing pipeline (Behavior Features + Scale + OneHot)."""
    return Pipeline(steps=build_preprocessor_steps())


def get_transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Return clean feature names after preprocessing from either prep or full Pipeline."""
    if "column_prep" in fitted_pipeline.named_steps:
        col_prep = fitted_pipeline.named_steps["column_prep"]
    elif "prep" in fitted_pipeline.named_steps:
        col_prep = fitted_pipeline.named_steps["prep"].named_steps["column_prep"]
    else:
        raise KeyError("Pipeline does not contain 'column_prep' or 'prep' step.")
    return [str(name) for name in col_prep.get_feature_names_out()]


def run_feature_selection_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Rank preprocessed features using Mutual Information & Random Forest importance on X_train only."""
    ensure_directories()
    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train, y_train)
    feature_names = get_transformed_feature_names(prep)

    mi_scores = mutual_info_classif(X_train_t, y_train, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf.fit(X_train_t, y_train)

    ranking_df = pd.DataFrame(
        {
            "feature": feature_names,
            "mutual_information": mi_scores,
            "rf_importance": rf.feature_importances_,
        }
    ).sort_values("mutual_information", ascending=False, ignore_index=True)

    ranking_df.to_csv(FEATURE_RANKING_PATH, index=False)

    # Plot Top 15 features by Mutual Information alongside RF Importance
    top15 = ranking_df.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    axes[0].barh(top15["feature"], top15["mutual_information"], color=PALETTE["primary_blue"], height=0.65)
    axes[0].set_title("Top 15 Features by Mutual Information (Train Only)")
    axes[0].set_xlabel("Mutual Information Score")

    top15_rf = ranking_df.sort_values("rf_importance", ascending=False).head(15).iloc[::-1]
    axes[1].barh(top15_rf["feature"], top15_rf["rf_importance"], color=PALETTE["cyan"], height=0.65)
    axes[1].set_title("Top 15 Features by Tree Impurity Importance (Train Only)")
    axes[1].set_xlabel("Random Forest Importance")

    fig.suptitle(
        "Feature Selection Analysis (Leak-Free on Training Split)",
        fontsize=15,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_feature_selection_mi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return ranking_df


def run_pca_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Analyze cumulative explained variance and 2D projection via PCA on X_train only."""
    ensure_directories()
    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train, y_train)

    pca_full = PCA(random_state=RANDOM_STATE)
    X_pca = pca_full.fit_transform(X_train_t)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    total_dims = int(X_train_t.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    x_dims = np.arange(1, total_dims + 1)
    axes[0].bar(
        x_dims,
        pca_full.explained_variance_ratio_ * 100.0,
        alpha=0.45,
        color=PALETTE["cyan"],
        label="Individual Variance (%)",
    )
    axes[0].plot(
        x_dims,
        cum_var * 100.0,
        color=PALETTE["deep_blue"],
        marker="o",
        markersize=4,
        linewidth=2.2,
        label="Cumulative Variance (%)",
    )
    axes[0].axhline(90, color=PALETTE["orange"], linestyle="--", linewidth=1.4, label=f"90% Threshold ({n_90} PCs)")
    axes[0].axhline(95, color=PALETTE["purple"], linestyle="--", linewidth=1.4, label=f"95% Threshold ({n_95} PCs)")
    axes[0].set_xlabel("Principal Component Index")
    axes[0].set_ylabel("Explained Variance (%)")
    axes[0].set_title(f"PCA Scree & Cumulative Variance (Total Dims = {total_dims})")
    axes[0].legend(loc="center right", fontsize=9)

    y_arr = np.asarray(y_train)
    axes[1].scatter(
        X_pca[y_arr == 0, 0],
        X_pca[y_arr == 0, 1],
        alpha=0.35,
        s=14,
        color=PALETTE["green"],
        label="Retained (0)",
    )
    axes[1].scatter(
        X_pca[y_arr == 1, 0],
        X_pca[y_arr == 1, 1],
        alpha=0.45,
        s=16,
        color=PALETTE["orange"],
        label="Churned (1)",
    )
    axes[1].set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0] * 100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1] * 100:.1f}% var)")
    axes[1].set_title("2D PCA Projection of Customer Subscriptions (Train Split)")
    axes[1].legend(loc="best")

    fig.suptitle(
        "PCA Dimensionality Reduction Diagnostics",
        fontsize=15,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_pca_explained_variance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_preprocessed_dimensions": total_dims,
        "components_for_90pct_variance": n_90,
        "components_for_95pct_variance": n_95,
        "pc1_explained_variance_pct": round(float(pca_full.explained_variance_ratio_[0] * 100.0), 2),
        "pc2_explained_variance_pct": round(float(pca_full.explained_variance_ratio_[1] * 100.0), 2),
    }
    PCA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
