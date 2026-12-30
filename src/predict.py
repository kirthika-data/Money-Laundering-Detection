
import pandas as pd

from src.config import FEATURE_COLUMNS
from src.artifact_loader import load_artifacts
from src.preprocessing import prepare_features
from src.model_utils import (
    predict_probabilities,
    apply_threshold
)


def predict_money_laundering(data: pd.DataFrame) -> pd.DataFrame:
    """
    Predict whether an account is involved in money laundering.
    """

    # Load final model and optimized threshold
    pipeline, threshold = load_artifacts()

    # Validate and prepare input features
    data = prepare_features(data)

    # Generate prediction probabilities
    probabilities = predict_probabilities(pipeline, data)

    # Apply optimized classification threshold
    predictions = apply_threshold(probabilities, threshold)

    # Prepare prediction results
    results = pd.DataFrame({
        "Money_Laundering_Probability": probabilities,
        "Predicted_Status": predictions,
        "Prediction_Label": [
            "Suspicious" if prediction == 1 else "Normal"
            for prediction in predictions
        ]
    })

    return results
