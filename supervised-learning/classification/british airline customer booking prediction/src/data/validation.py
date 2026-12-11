import pandas as pd

from configs.config import REQUIRED_COLS


def validate_data(data: pd.DataFrame, required_cols: list = REQUIRED_COLS) -> None:
    """
    Validate the input data against the required columns.

    Args:
        data (pd.DataFrame): The input data to validate.
        required_cols (list): List of required column names.

    Returns:
        None
        
    """

    if data.empty:
        raise ValueError("The input data is empty.")

    missing_cols = [col for col in required_cols if col not in data.columns]


    for col in required_cols:
        if col not in data.columns:
            raise ValueError(f"Missing required column: {col}")

    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
