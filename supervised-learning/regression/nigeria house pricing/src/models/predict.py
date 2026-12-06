from pathlib import Path
import joblib
import pandas as pd
from src.utils.config import get_settings

def load_model_bundle() -> dict:
    settings = get_settings()
    path = Path(settings.model_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"Model artifact missing at {path}. Run python -m src.models.train")
    return joblib.load(path)

def predict_one(payload: dict, bundle: dict | None = None) -> float:
    bundle = bundle or load_model_bundle()
    row = pd.DataFrame([payload])
    return float(bundle["pipeline"].predict(row)[0])
