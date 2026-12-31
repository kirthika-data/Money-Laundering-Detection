
from src.config import FEATURE_COLUMNS


def get_selected_features(df):
    """
    Select the 15 features required by the final model.
    """

    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing selected features: {missing_features}"
        )

    return df[FEATURE_COLUMNS].copy()
