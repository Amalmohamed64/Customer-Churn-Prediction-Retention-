"""Automated test suite for data quality, leak-free features, models, and MLflow logs."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from predict import get_sample_customers, score_customers
from src.config import (
    CLEAN_DATA_PATH,
    ENGINEERED_BEHAVIOR_FEATURES,
    FINAL_MODEL_PATH,
    MLFLOW_HISTORY_CSV_PATH,
    MODELS_DIR,
    RAW_DATA_PATH,
    TARGET_COL,
)
from src.data_loader import audit_and_clean_data
from src.features import CustomerBehaviorFeatureEngineer, build_preprocessor


def test_raw_and_cleaned_datasets_exist_and_are_clean() -> None:
    assert RAW_DATA_PATH.exists(), "Raw dataset CSV is missing"
    assert CLEAN_DATA_PATH.exists(), "Cleaned dataset CSV is missing"

    clean_df = pd.read_csv(CLEAN_DATA_PATH)
    assert len(clean_df) == 7043
    assert clean_df.isna().sum().sum() == 0
    assert pd.api.types.is_float_dtype(clean_df["TotalCharges"])
    assert set(clean_df[TARGET_COL].unique()) == {0, 1}


def test_audit_and_clean_handles_blank_total_charges_and_redundant_labels() -> None:
    sample_raw = pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 20.0,
                "TotalCharges": " ",
                "Churn": "No",
            }
        ]
    )
    cleaned, audit = audit_and_clean_data(sample_raw)
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert cleaned.loc[0, "OnlineSecurity"] == "No"
    assert cleaned.loc[0, "MultipleLines"] == "No"
    assert cleaned.loc[0, "SeniorCitizen"] == "No"
    assert cleaned.loc[0, TARGET_COL] == 0
    assert audit["total_missing_after_cleaning"] == 0


def test_behavior_feature_engineer_creates_expected_features_without_mutation() -> None:
    samples = get_sample_customers()
    original_cols = list(samples.columns)
    eng = CustomerBehaviorFeatureEngineer()
    transformed = eng.fit_transform(samples)

    assert list(samples.columns) == original_cols, "Input DataFrame must not be mutated"
    for col in ENGINEERED_BEHAVIOR_FEATURES:
        assert col in transformed.columns
        assert np.all(np.isfinite(transformed[col].values))

    assert transformed.loc[0, "is_early_tenure"] == 1.0
    assert transformed.loc[1, "is_early_tenure"] == 0.0
    assert transformed.loc[0, "is_autopay"] == 0.0
    assert transformed.loc[1, "is_autopay"] == 1.0


def test_preprocessor_no_leakage_and_consistent_dimensions() -> None:
    clean_df = pd.read_csv(CLEAN_DATA_PATH).drop(columns=["customerID", TARGET_COL])
    train_slice = clean_df.iloc[:500]
    test_slice = clean_df.iloc[500:600]

    prep = build_preprocessor()
    X_tr = prep.fit_transform(train_slice)
    X_te = prep.transform(test_slice)

    assert X_tr.shape[1] == X_te.shape[1]
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_te))


def test_all_five_models_and_final_champion_predict_valid_probabilities() -> None:
    expected_models = [
        "logistic_regression.joblib",
        "decision_tree.joblib",
        "knn.joblib",
        "svm.joblib",
        "gradient_boosting.joblib",
        "final_churn_model.joblib",
    ]
    samples = get_sample_customers()

    for filename in expected_models:
        model_path = MODELS_DIR / filename
        assert model_path.exists(), f"Missing model artifact: {model_path}"
        est = joblib.load(model_path)
        probs = est.predict_proba(samples)[:, 1]
        assert probs.shape == (2,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    scored = score_customers(samples, model_path=FINAL_MODEL_PATH)
    assert scored.loc[0, "churn_probability"] > scored.loc[1, "churn_probability"]


def test_mlflow_history_contains_all_required_metrics_and_stages() -> None:
    assert MLFLOW_HISTORY_CSV_PATH.exists(), "MLflow history CSV missing"
    df_hist = pd.read_csv(MLFLOW_HISTORY_CSV_PATH)
    assert len(df_hist) >= 18

    for col in ("test_precision", "test_recall", "test_f1", "test_accuracy", "f1_overfit_gap"):
        assert col in df_hist.columns
        assert df_hist[col].notna().all()

    tuned = df_hist[df_hist["stage"] == "Stage 4 - Tuned"]
    assert set(tuned["model_name"]) == {
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "SVM",
        "Gradient Boosting",
    }
