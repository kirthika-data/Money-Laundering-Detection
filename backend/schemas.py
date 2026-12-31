
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    """Input schema for the 15 selected model features."""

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


class PredictionResponse(BaseModel):
    money_laundering_probability: float
    predicted_status: int
    prediction_label: str
