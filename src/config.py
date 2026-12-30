
from pathlib import Path

# Project Root Directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Project Directories
DATASET_DIR = BASE_DIR / "Dataset"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "Results"

# Final Model Files
MODEL_PATH = MODELS_DIR / "trained_model" / "final_money_laundering_model.pkl"

THRESHOLD_PATH = MODELS_DIR / "threshold" / "final_threshold.pkl"

PIPELINE_PATH = MODELS_DIR / "final_pipeline" / "final_money_laundering_pipeline.joblib"

# Dataset Configuration
TARGET_COLUMN = "money_laundering_status"
TRAIN_DATA_PATH = DATASET_DIR / "split" / "Train_Selected_Features.csv"

# Selected Features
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

# Model Configuration
MODEL_NAME = "Tuned LightGBM"
DEFAULT_THRESHOLD = 0.7692 
