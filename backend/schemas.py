from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    high_risk_jurisdiction_transaction_pct: float = Field(..., ge=0, le=100)
    cash_transaction_ratio: float = Field(..., ge=0, le=1)
    source_of_funds_confidence_score: float = Field(..., ge=0, le=100)
    cross_border_transaction_ratio: float = Field(..., ge=0, le=1)
    account_activity_consistency_score: float = Field(..., ge=0, le=100)
    documentation_completeness_pct: float = Field(..., ge=0, le=100)
    customer_profile_quality_score: float = Field(..., ge=0, le=100)
    transaction_data_coverage_pct: float = Field(..., ge=0, le=100)
    counterparty_data_quality_score: float = Field(..., ge=0, le=100)
    customer_contact_verification_score: float = Field(..., ge=0, le=100)
    historical_review_quality_score: float = Field(..., ge=0, le=100)
    cash_transaction_count: int = Field(..., ge=0)
    cross_border_transaction_count: int = Field(..., ge=0)
    days_since_last_profile_update: int = Field(..., ge=0)
    kyc_document_age_days: int = Field(..., ge=0)


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    suspicious_probability: float
    classification_threshold: float
