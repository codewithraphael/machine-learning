import pandas as pd

NUMERIC_FEATURES = ["bedrooms", "bathrooms", "area_sqm", "property_age", "has_parking"]
CATEGORICAL_FEATURES = ["city", "neighborhood", "property_type", "furnishing"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def create_features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")
    features = frame[FEATURE_COLUMNS].copy()
    features["has_parking"] = features["has_parking"].astype(int)
    return features
