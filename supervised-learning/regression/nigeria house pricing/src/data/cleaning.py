import pandas as pd

def clean_data(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=["monthly_rent_ngn", "area_sqm", "city", "property_type"])
    cleaned = cleaned[(cleaned["monthly_rent_ngn"] > 0) & (cleaned["area_sqm"] > 0)]
    cleaned = cleaned[(cleaned["bedrooms"] >= 0) & (cleaned["bathrooms"] > 0)]
    return cleaned.reset_index(drop=True)
