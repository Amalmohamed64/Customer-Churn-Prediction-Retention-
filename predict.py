"""Inference script for scoring customer churn risk using the final trained model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import FINAL_MODEL_PATH


def classify_risk_tier(probability: float) -> tuple[str, str]:
    """Map churn probability to an actionable retention risk tier."""
    if probability >= 0.60:
        return (
            "HIGH RISK",
            "Immediate retention intervention: offer annual contract discount + TechSupport bundle.",
        )
    if probability >= 0.30:
        return (
            "MEDIUM RISK",
            "Proactive outreach: incentivize AutoPay switch and OnlineSecurity add-on.",
        )
    return (
        "LOW RISK",
        "Maintain standard engagement and loyalty communication.",
    )


def score_customers(df: pd.DataFrame, model_path: Path = FINAL_MODEL_PATH) -> pd.DataFrame:
    """Score one or more customer rows and return probabilities, labels, and actions."""
    model = joblib.load(model_path)
    probs = model.predict_proba(df)[:, 1]
    preds = model.predict(df)

    results = []
    for idx, (prob, pred) in enumerate(zip(probs, preds)):
        tier, action = classify_risk_tier(float(prob))
        cid = df.iloc[idx]["customerID"] if "customerID" in df.columns else f"CUST-{idx + 1:03d}"
        results.append(
            {
                "customerID": cid,
                "predicted_churn": int(pred),
                "churn_probability": round(float(prob), 4),
                "risk_tier": tier,
                "recommended_action": action,
            }
        )
    return pd.DataFrame(results)


def get_sample_customers() -> pd.DataFrame:
    """Two contrasting customer archetypes for quick CLI demonstration."""
    return pd.DataFrame(
        [
            {
                "customerID": "DEMO-HIGH-RISK",
                "gender": "Female",
                "SeniorCitizen": "No",
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 94.50,
                "TotalCharges": 189.00,
            },
            {
                "customerID": "DEMO-LOW-RISK",
                "gender": "Male",
                "SeniorCitizen": "No",
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 54,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 68.25,
                "TotalCharges": 3685.50,
            },
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customer churn risk with the final trained pipeline.")
    parser.add_argument("--input", type=Path, default=None, help="Optional path to a CSV of customers to score.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save scored predictions CSV.")
    args = parser.parse_args()

    if not FINAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Final trained model not found at {FINAL_MODEL_PATH}. Run `python run_pipeline.py` first."
        )

    df_in = pd.read_csv(args.input) if args.input else get_sample_customers()
    scored = score_customers(df_in)

    if args.output:
        scored.to_csv(args.output, index=False)
        print(f"Saved {len(scored)} predictions to {args.output}")
    else:
        print(json.dumps(scored.to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()
