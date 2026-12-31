
import numpy as np
import pandas as pd


def predict_probabilities(
    model,
    data: pd.DataFrame
) -> np.ndarray:
    """
    Generate positive-class prediction probabilities.
    """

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
    """
    Convert probabilities into binary predictions
    using the optimized classification threshold.
    """

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    return (probabilities >= threshold).astype(int)
