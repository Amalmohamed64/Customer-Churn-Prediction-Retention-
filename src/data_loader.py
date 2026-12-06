"""Data acquisition, quality auditing, and cleaning for IBM Telco Customer Churn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import (
    CLEAN_DATA_PATH,
    DATASET_URL,
    ID_COL,
    QUALITY_AUDIT_PATH,
    RAW_DATA_PATH,
    REDUNDANT_INTERNET_COLS,
    TARGET_COL,
    ensure_directories,
)


def download_raw_data(
    url: str = DATASET_URL,
    output_path: Path = RAW_DATA_PATH,
    force: bool = False,
) -> Path:
    """Download the IBM Telco Customer Churn dataset if not already cached locally."""
    ensure_directories()
    if output_path.exists() and not force:
        return output_path

    response = requests.get(url, timeout=30)
    response.raise_for_status()
    output_path.write_bytes(response.content)
    return output_path


def audit_and_clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit raw data anomalies and return a cleaned DataFrame plus audit report."""
    raw = df.copy()

    # Pre-cleaning quality diagnostics
    total_charges_str = raw["TotalCharges"].astype(str).str.strip()
    blank_total_charges_mask = total_charges_str.eq("")
    blank_total_charges_count = int(blank_total_charges_mask.sum())
    blank_tenure_values = raw.loc[blank_total_charges_mask, "tenure"].tolist()

    redundant_internet_counts = {
        col: int((raw[col] == "No internet service").sum())
        for col in REDUNDANT_INTERNET_COLS
    }
    redundant_phone_count = int((raw["MultipleLines"] == "No phone service").sum())
    duplicate_ids = int(raw[ID_COL].duplicated().sum()) if ID_COL in raw.columns else 0
    exact_duplicate_rows = int(raw.duplicated().sum())

    # Clean data cleanly without Pandas 3.0 chained-assignment pitfalls
    cleaned = raw.copy()
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )
    # All blank TotalCharges occur at tenure == 0 (newly onboarded customers with 0 billed cycles)
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(0.0).astype(float)
    cleaned["tenure"] = cleaned["tenure"].astype(int)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype(float)

    for col in REDUNDANT_INTERNET_COLS:
        cleaned[col] = cleaned[col].replace({"No internet service": "No"})
    cleaned["MultipleLines"] = cleaned["MultipleLines"].replace({"No phone service": "No"})

    # Standardize SeniorCitizen (0/1 -> No/Yes) for uniform categorical encoding
    if pd.api.types.is_numeric_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Encode binary target: Yes -> 1 (Churn), No -> 0 (Retained)
    if cleaned[TARGET_COL].dtype != "int64" and not pd.api.types.is_integer_dtype(cleaned[TARGET_COL]):
        cleaned[TARGET_COL] = cleaned[TARGET_COL].map({"No": 0, "Yes": 1}).astype(int)

    churn_positive = int((cleaned[TARGET_COL] == 1).sum())
    churn_negative = int((cleaned[TARGET_COL] == 0).sum())
    total_rows = int(len(cleaned))

    audit: dict[str, Any] = {
        "raw_shape": [int(raw.shape[0]), int(raw.shape[1])],
        "clean_shape": [int(cleaned.shape[0]), int(cleaned.shape[1])],
        "duplicate_customer_ids": duplicate_ids,
        "exact_duplicate_rows": exact_duplicate_rows,
        "total_charges_blank_count": blank_total_charges_count,
        "blank_total_charges_tenure_values": [int(x) for x in blank_tenure_values],
        "redundant_no_internet_service_counts": redundant_internet_counts,
        "redundant_no_phone_service_count": redundant_phone_count,
        "missing_values_after_cleaning": {
            col: int(cnt) for col, cnt in cleaned.isna().sum().items() if cnt > 0
        },
        "total_missing_after_cleaning": int(cleaned.isna().sum().sum()),
        "target_distribution": {
            "retained_0": churn_negative,
            "churned_1": churn_positive,
            "churn_rate_pct": round(100.0 * churn_positive / total_rows, 2) if total_rows > 0 else 0.0,
            "imbalance_ratio_neg_to_pos": round(churn_negative / churn_positive, 2) if churn_positive > 0 else None,
        },
    }

    return cleaned, audit


def load_and_prepare_dataset(force_download: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download, audit, clean, and persist the Telco Customer Churn dataset."""
    ensure_directories()
    raw_path = download_raw_data(force=force_download)
    raw_df = pd.read_csv(raw_path)
    clean_df, audit = audit_and_clean_data(raw_df)

    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    QUALITY_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return clean_df, audit
