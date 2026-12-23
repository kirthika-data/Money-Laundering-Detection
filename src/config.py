from pathlib import Path

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "Dataset"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "Results"

# Model artifact paths
PIPELINE_PATH = (
    MODELS_DIR / "final_pipeline" /
    "final_money_laundering_pipeline.joblib"
)

MODEL_PATH = (
    MODELS_DIR / "trained_model" /
    "final_money_laundering_model.pkl"
)

SCALER_PATH = (
    MODELS_DIR / "preprocessing" /
    "final_scaler.pkl"
)

THRESHOLD_PATH = (
    MODELS_DIR / "threshold" /
    "final_threshold.pkl"
)

# Target column
TARGET_COLUMN = "money_laundering_status"

# Selected features
FEATURE_COLUMNS = [
    "account_activity_consistency_score",
    "high_risk_jurisdiction_transaction_pct",
    "customer_contact_verification_score",
    "counterparty_data_quality_score",
    "historical_review_quality_score",
    "customer_profile_quality_score",
    "source_of_funds_confidence_score",
    "payment_service_availability_pct",
    "days_since_last_profile_update",
    "documentation_completeness_pct",
    "transaction_data_coverage_pct",
    "kyc_document_age_days",
    "account_age_days",
    "average_account_balance_usd",
    "cross_border_transaction_ratio"
]

# Prediction labels
NORMAL_ACCOUNT = 0
SUSPICIOUS_ACCOUNT = 1