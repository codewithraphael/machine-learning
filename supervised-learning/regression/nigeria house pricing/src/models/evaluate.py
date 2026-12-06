import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from src.data.ingestion import load_data
from src.data.cleaning import clean_data
from src.features.feature_engineering import create_features
from src.utils.config import get_settings

ROOT = Path(__file__).resolve().parents[2]

def evaluate() -> dict:
    settings = get_settings()
    bundle = joblib.load(ROOT / settings.model_path)
    frame = clean_data(load_data(ROOT / "data/raw/house_rent.csv"))
    X = create_features(frame)
    y = frame["monthly_rent_ngn"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = bundle["pipeline"].predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
        "r2": float(r2_score(y_test, pred)),
    }
    output = ROOT / "artifacts/reports/evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
