import pandas as pd
from src.data.ingestion import REQUIRED_COLUMNS

def validate_data(frame: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("No records supplied")
    if frame["monthly_rent_ngn"].isna().any():
        raise ValueError("Target contains null values")
    if (frame["monthly_rent_ngn"] <= 0).any():
        raise ValueError("Target must be positive")
    if (frame["area_sqm"] <= 0).any():
        raise ValueError("area_sqm must be positive")
    if (frame["bedrooms"] < 0).any() or (frame["bathrooms"] <= 0).any():
        raise ValueError("Bedroom/bathroom values are outside allowed range")
