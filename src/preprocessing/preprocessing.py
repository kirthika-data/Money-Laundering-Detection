
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS


def validate_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the input data for model prediction.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    data = data[FEATURE_COLUMNS].copy()

    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    if data.isnull().any().any():
        raise ValueError("Input contains missing or non-numeric values.")

    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Input contains infinite values.")

    return data


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare validated features for model prediction.
    """

    return validate_features(data)
