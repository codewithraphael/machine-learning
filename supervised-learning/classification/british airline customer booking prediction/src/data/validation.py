import pandas as pd

from src.configs.config import REQUIRED_COLS


def validate_data(data: pd.DataFrame, required_cols: list = REQUIRED_COLS) -> None:
    """
    Validate the input data against the required columns.

    checks:
        - if dataset is empty
        - missing columns in required columns of the dataset
        - missing values in each columns

    Args:
        data (pd.DataFrame): The input data to validate.
        required_cols (list): List of required column names.

    Returns:
        None
        
    """

    if data.empty:
        raise ValueError("dataset cannot be empty.")

    missing_cols = [col for col in required_cols if col not in data.columns]

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    for col in required_cols:
        if data[col].isnull().any():
            print(f'Missing Values found in {col}')