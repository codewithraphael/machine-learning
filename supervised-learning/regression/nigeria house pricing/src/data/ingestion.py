from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "city", "neighborhood", "property_type", "bedrooms", "bathrooms",
    "area_sqm", "furnishing", "has_parking", "property_age", "monthly_rent_ngn"
}

def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run python -m scripts.generate_sample_data")
    frame = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no rows")
    return frame
