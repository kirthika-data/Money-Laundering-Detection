
from pathlib import Path
import joblib


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent


# Saved model pipeline path
PIPELINE_PATH = (
    BASE_DIR
    / "models"
    / "final_pipeline"
    / "final_money_laundering_pipeline.joblib"
)


# Saved classification threshold path
THRESHOLD_PATH = (
    BASE_DIR
    / "models"
    / "threshold"
    / "final_threshold.pkl"
)


def load_model_pipeline():
    """Load the saved preprocessing and classification pipeline."""

    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Model pipeline not found: {PIPELINE_PATH}"
        )

    return joblib.load(PIPELINE_PATH)


def load_classification_threshold():
    """Load the saved classification threshold."""

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Classification threshold not found: {THRESHOLD_PATH}"
        )

    threshold_data = joblib.load(THRESHOLD_PATH)

    if isinstance(threshold_data, dict):
        value = threshold_data.get(
            "threshold",
            threshold_data.get("best_threshold")
        )

        if value is None:
            raise ValueError(
                "Threshold dictionary must contain "
                "'threshold' or 'best_threshold'."
            )

        threshold = float(value)

    else:
        threshold = float(
            threshold_data.item()
            if hasattr(threshold_data, "item")
            else threshold_data
        )

    if not 0 < threshold < 1:
        raise ValueError(
            f"Invalid classification threshold: {threshold}"
        )

    return threshold
