
import pandas as pd

from src.config import DATASET_DIR


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform data cleaning:
    1. Check missing values.
    2. Remove duplicate records.
    3. Handle missing numerical values using median.
    """

    df = df.copy()

    # Check missing values
    missing_values = df.isnull().sum()

    print("Missing Values in Each Column:")
    print(missing_values[missing_values > 0])

    print("\nTotal Missing Values:", df.isnull().sum().sum())

    # Check and remove duplicates
    duplicates = df.duplicated().sum()

    print("\nTotal Duplicate Records:", duplicates)

    df = df.drop_duplicates()

    print("\nDuplicate records removed successfully!")
    print("Updated Dataset Shape:", df.shape)
    print("Remaining Duplicates:", df.duplicated().sum())

    # Handle missing numerical values using median
    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    df[numerical_columns] = df[numerical_columns].fillna(
        df[numerical_columns].median()
    )

    print("\nMissing numerical values handled successfully!")
    print("Remaining Missing Values:", df.isnull().sum().sum())

    return df


def save_cleaned_dataset(df: pd.DataFrame) -> None:
    """
    Save the cleaned dataset in the processed directory.
    """

    processed_path = DATASET_DIR / "processed"
    processed_path.mkdir(parents=True, exist_ok=True)

    output_path = (
        processed_path / "Cleaned_Money_Laundering_Detection.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nCleaned Dataset Saved Successfully!")
    print("Saved Location:", output_path)
    print("Dataset Shape:", df.shape)
