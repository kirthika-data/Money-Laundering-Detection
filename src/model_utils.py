import numpy as np
import pandas as pd


def validate_input(data: pd.DataFrame, expected_features: list) -> pd.DataFrame:
    """Validate input data before prediction."""

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input dataset is empty.")

    missing_features = [
        feature for feature in expected_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    data = data[expected_features].copy()

    if data.isnull().any().any():
        raise ValueError("Input data contains missing values.")

    return data


def predict_probabilities(model, data: pd.DataFrame) -> np.ndarray:
    """Generate prediction probabilities."""

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "The selected model does not support predict_proba()."
        )

    probabilities = model.predict_proba(data)[:, 1]

    return probabilities


def apply_threshold(
    probabilities: np.ndarray,
    threshold: float
) -> np.ndarray:
    """Convert prediction probabilities into binary classes."""

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    return (probabilities >= threshold).astype(int) 