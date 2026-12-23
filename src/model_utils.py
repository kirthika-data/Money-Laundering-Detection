import joblib

from src.config import (
    PIPELINE_PATH,
    THRESHOLD_PATH
)


def load_pipeline():
    """Load the final preprocessing and classification pipeline."""

    if not PIPELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Pipeline file not found: {PIPELINE_PATH}"
        )

    return joblib.load(PIPELINE_PATH)


def load_threshold():
    """Load the optimized classification threshold."""

    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    threshold = joblib.load(THRESHOLD_PATH)

    if not isinstance(threshold, (int, float)):
        raise ValueError("Invalid threshold value.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    return float(threshold)


def load_artifacts():
    """Load all required prediction artifacts."""

    pipeline = load_pipeline()
    threshold = load_threshold()

    return pipeline, threshold