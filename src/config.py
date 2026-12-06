"""Central configuration and constants for the DEPI Customer Churn Capstone."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "telco_cleaned.csv"

MODELS_DIR = PROJECT_ROOT / "models"
FINAL_MODEL_PATH = MODELS_DIR / "final_churn_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
QUALITY_AUDIT_PATH = REPORTS_DIR / "data_quality_audit.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
FEATURE_RANKING_PATH = REPORTS_DIR / "feature_selection_ranking.csv"
PCA_SUMMARY_PATH = REPORTS_DIR / "pca_summary.json"
EVALUATION_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"
MLFLOW_HISTORY_CSV_PATH = REPORTS_DIR / "mlflow_experiment_history.csv"
EDA_REPORT_PATH = REPORTS_DIR / "EDA_Report.md"
MODEL_COMPARISON_REPORT_PATH = REPORTS_DIR / "Model_Comparison_Report.md"

DOCS_DIR = PROJECT_ROOT / "docs"
DOCS_ASSETS_DIR = DOCS_DIR / "assets"
PRESENTATION_DIR = PROJECT_ROOT / "presentation"
INFOGRAPHIC_DIR = PROJECT_ROOT / "infographic"

MLFLOW_DB_PATH = PROJECT_ROOT / "mlflow.db"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_EXPERIMENT_NAME = "Customer_Churn_Retention_Intelligence"

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

DEPI_TRACK_NAME = "Microsoft Azure Machine Learning"
PROJECT_TITLE = "Customer Churn Prediction & Retention Intelligence Platform"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

REDUNDANT_INTERNET_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

SERVICE_COUNT_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PROTECTION_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]

STREAMING_SERVICE_COLS = [
    "StreamingTV",
    "StreamingMovies",
]

RAW_NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

ENGINEERED_BEHAVIOR_FEATURES = [
    "total_services",
    "protection_services",
    "streaming_services",
    "avg_monthly_spend",
    "charge_delta",
    "cost_per_service",
    "is_early_tenure",
    "is_autopay",
]

NUMERICAL_FEATURES = RAW_NUMERICAL_FEATURES + ENGINEERED_BEHAVIOR_FEATURES

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

TARGET_COL = "Churn"
ID_COL = "customerID"

PALETTE = {
    "deep_blue": "#0F2B5B",
    "primary_blue": "#1D4ED8",
    "cyan": "#0891B2",
    "purple": "#6D28D9",
    "orange": "#EA580C",
    "green": "#059669",
    "slate": "#475569",
    "light_bg": "#F8FAFC",
}


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for path in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        DOCS_ASSETS_DIR,
        PRESENTATION_DIR,
        INFOGRAPHIC_DIR,
        MLRUNS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
