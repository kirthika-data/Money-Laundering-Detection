
import pandas as pd

from src.pipelines.pipeline import run_prediction_pipeline


def predict_money_laundering(
    data: pd.DataFrame,
    model_pipeline=None,
    threshold=None
) -> pd.DataFrame:
    """
    Generate money laundering predictions.
    """

    results = run_prediction_pipeline(
        data=data,
        model_pipeline=model_pipeline,
        threshold=threshold
    )

    return results
