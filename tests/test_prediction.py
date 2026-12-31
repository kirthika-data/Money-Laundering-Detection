
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS
from src.pipelines.predict import predict_money_laundering


def test_prediction_output():
    # Create sample input using all selected features
    sample_data = pd.DataFrame([
        [0.8, 0.2, 0.9, 0.85, 0.9,
         0.88, 0.9, 0.95, 30, 0.9,
         0.95, 60, 365, 50000, 0.2]
    ], columns=FEATURE_COLUMNS)

    # Generate prediction
    results = predict_money_laundering(sample_data)

    # Check output
    assert isinstance(results, pd.DataFrame)
    assert len(results) == 1

    expected_columns = [
        "Money_Laundering_Probability",
        "Predicted_Status",
        "Prediction_Label"
    ]

    assert list(results.columns) == expected_columns


def test_prediction_values():
    sample_data = pd.DataFrame(
        [[0.8, 0.2, 0.9, 0.85, 0.9,
          0.88, 0.9, 0.95, 30, 0.9,
          0.95, 60, 365, 50000, 0.2]],
        columns=FEATURE_COLUMNS
    )

    results = predict_money_laundering(sample_data)

    assert results["Money_Laundering_Probability"].between(0, 1).all()
    assert results["Predicted_Status"].isin([0, 1]).all()
    assert results["Prediction_Label"].isin(
        ["Normal", "Suspicious"]
    ).all()


def test_missing_feature():
    sample_data = pd.DataFrame(
        [[0.8, 0.2, 0.9]],
        columns=FEATURE_COLUMNS[:3]
    )

    with pytest.raises(ValueError):
        predict_money_laundering(sample_data)
