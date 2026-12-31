
import pandas as pd

from src.features.feature_selection import get_selected_features
from src.preprocessing.preprocessing import prepare_features
from src.models.artifact_loader import load_artifacts
from src.models.model_utils import (
    predict_probabilities,
    apply_threshold
)


def run_prediction_pipeline(
    data: pd.DataFrame,
    model_pipeline=None,
    threshold=None
) -> pd.DataFrame:
    """
    Execute the complete prediction pipeline.
    """

    # Select the required model features
    selected_data = get_selected_features(data)

    # Validate and prepare features
    prepared_data = prepare_features(selected_data)

    # Load model artifacts if not provided
    if model_pipeline is None or threshold is None:
        model_pipeline, threshold = load_artifacts()

    # Generate prediction probabilities
    probabilities = predict_probabilities(
        model_pipeline,
        prepared_data
    )

    # Apply classification threshold
    predictions = apply_threshold(
        probabilities,
        threshold
    )

    return pd.DataFrame({
        "Money_Laundering_Probability": probabilities,
        "Predicted_Status": predictions,
        "Prediction_Label": [
            "Suspicious" if prediction == 1 else "Normal"
            for prediction in predictions
        ]
    })
