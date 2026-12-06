import json
from pathlib import Path
from src.models.registry import register_model

if __name__ == "__main__":
    metrics_path = Path("artifacts/reports/latest_training_metrics.json")
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    register_model("local-dev", "artifacts/models/house_rent_pipeline.joblib", metrics)
    print("Registered local-dev as candidate")
