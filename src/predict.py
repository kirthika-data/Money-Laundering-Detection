
import pandas as pd

from src.config import FEATURE_COLUMNS
from src.pipeline import (
    load_model_pipeline,
    load_classification_threshold
)


def predict_account(account_features):
    """
    Predict whether an account is Normal or Suspicious.

    Parameters
    ----------
    account_features : dict
        Account details containing all selected features.

    Returns
    -------
    dict
        Prediction label, class and suspicious probability.
    """

    # Validate input
    if not isinstance(account_features, dict):
        raise TypeError(
            "Account features must be provided as a dictionary."
        )

    # Check for missing features
    missing_features = [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in account_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Arrange features in the training order
    input_data = pd.DataFrame(
        [[account_features[feature] for feature in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS
    )

    # Convert feature values to numeric
    input_data = input_data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Validate numeric values
    if input_data.isnull().any().any():
        raise ValueError(
            "All feature values must be valid numeric values."
        )

    # Load saved model pipeline and threshold
    model_pipeline = load_model_pipeline()
    threshold = load_classification_threshold()

    # Generate prediction probabilities
    probabilities = model_pipeline.predict_proba(input_data)

    # Identify the probability column for class 1
    classes = list(model_pipeline.classes_)

    if 1 not in classes:
        raise ValueError(
            "The trained model does not contain class 1."
        )

    suspicious_index = classes.index(1)

    suspicious_probability = float(
        probabilities[0][suspicious_index]
    )

    # Apply the selected classification threshold
    prediction = int(
        suspicious_probability >= threshold
    )

    # Assign prediction label
    prediction_label = (
        "Suspicious" if prediction == 1 else "Normal"
    )

    return {
        "prediction": prediction,
        "label": prediction_label,
        "suspicious_probability": round(
            suspicious_probability, 4
        ),
        "classification_threshold": round(
            threshold, 4
        )
    }
