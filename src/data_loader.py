import pandas as pd
from pathlib import Path

from src.config import DATASET_DIR


def load_dataset(file_name: str) -> pd.DataFrame:
    """
    Load a CSV dataset from the project Dataset folder.
    """

    file_path = DATASET_DIR / file_name

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}"
        )

    try:
        return pd.read_csv(file_path, encoding="utf-8")

    except Exception as error:
        raise RuntimeError(
            f"Unable to load dataset: {error}"
        ) from error


def load_dataset_from_path(file_path: str) -> pd.DataFrame:
    """
    Load a CSV dataset using a custom file path.
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    try:
        return pd.read_csv(path, encoding="utf-8")

    except Exception as error:
        raise RuntimeError(
            f"Unable to load dataset: {error}"
        ) from error 