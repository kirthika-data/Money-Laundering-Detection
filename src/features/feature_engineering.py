
import numpy as np
import pandas as pd


def create_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create transaction activity and behaviour features.
    """

    df = df.copy()

    # Transaction ratio features
    df["cash_transaction_ratio"] = (
        df["cash_transaction_count"]
        / df["transaction_count_90d"].replace(0, np.nan)
    )

    df["cross_border_transaction_ratio"] = (
        df["cross_border_transaction_count"]
        / df["transaction_count_90d"].replace(0, np.nan)
    )

    df["failed_transaction_ratio"] = (
        df["failed_transaction_count"]
        / df["transaction_count_90d"].replace(0, np.nan)
    )

    ratio_columns = [
        "cash_transaction_ratio",
        "cross_border_transaction_ratio",
        "failed_transaction_ratio"
    ]

    df[ratio_columns] = df[ratio_columns].fillna(0)

    # Transaction activity features
    df["average_transactions_per_active_day"] = (
        df["transaction_count_90d"]
        / df["active_transaction_days"].replace(0, np.nan)
    )

    df["reversed_transaction_ratio"] = (
        df["reversed_transaction_count"]
        / df["transaction_count_90d"].replace(0, np.nan)
    )

    activity_columns = [
        "average_transactions_per_active_day",
        "reversed_transaction_ratio"
    ]

    df[activity_columns] = df[activity_columns].fillna(0)

    return df


def get_engineered_feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate descriptive statistics for engineered features.
    """

    new_features = [
        "cash_transaction_ratio",
        "cross_border_transaction_ratio",
        "failed_transaction_ratio",
        "average_transactions_per_active_day",
        "reversed_transaction_ratio"
    ]

    return df[new_features].describe()
