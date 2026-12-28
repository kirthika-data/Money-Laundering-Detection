# Money Laundering Detection – FastAPI Backend
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "final_pipeline"
    / "final_money_laundering_pipeline.joblib"
)

THRESHOLD_PATH = (
    BASE_DIR / "models" / "threshold" / "final_threshold.pkl"
)

# Load model and threshold
model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)

# Expected input features
FEATURES = list(model.feature_names_in_)

app = FastAPI(
    title="Money Laundering Detection API",
    description="API for detecting potentially suspicious accounts.",
    version="1.0.0"
)


class TransactionInput(BaseModel):
    account_activity_consistency_score: float
    high_risk_jurisdiction_transaction_pct: float
    customer_contact_verification_score: float
    counterparty_data_quality_score: float
    historical_review_quality_score: float
    customer_profile_quality_score: float
    source_of_funds_confidence_score: float
    payment_service_availability_pct: float
    days_since_last_profile_update: float
    documentation_completeness_pct: float
    transaction_data_coverage_pct: float
    kyc_document_age_days: float
    account_age_days: float
    average_account_balance_usd: float
    cross_border_transaction_ratio: float


@app.get("/")
def home():
    return {
        "message": "Money Laundering Detection API is running"
    }


@app.post("/predict")
def predict(data: TransactionInput):

    input_data = pd.DataFrame(
        [data.model_dump()],
        columns=FEATURES
    )

    probability = float(model.predict_proba(input_data)[0][1])

    prediction = (
        "Suspicious" if probability >= threshold else "Normal"
    )

    return {
        "prediction": prediction,
        "suspicious_probability": round(probability, 4),
        "threshold": round(float(threshold), 4)
    }
