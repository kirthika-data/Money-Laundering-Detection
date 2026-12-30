import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS


def validate_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and arrange input data using the selected features.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # Check required features
    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Arrange features in training order
    data = data[FEATURE_COLUMNS].copy()

    # Convert features to numeric values
    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    # Check missing values
    if data.isnull().any().any():
        raise ValueError(
            "Input data contains missing or non-numeric values."
        )

    # Check infinite values
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(
            "Input data contains infinite values."
        )

    return data


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare input features for the final ML pipeline.
    """

    return validate_features(data) 