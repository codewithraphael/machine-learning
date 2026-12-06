import json
import logging
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from src.data.ingestion import load_data
from src.data.cleaning import clean_data
from src.data.validation import validate_data
from src.features.feature_engineering import create_features
from src.features.preprocessing import build_preprocessor
from src.models.model_factory import create_model
from src.utils.config import get_settings

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]

def train() -> dict:
    settings = get_settings()
    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    frame = clean_data(load_data(ROOT / config["data"]["path"]))
    validate_data(frame)
    X = create_features(frame)
    y = frame[config["data"]["target"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["data"]["test_size"],
        random_state=config["project"]["random_state"]
    )
    params = config["training"].copy()
    estimator_name = params.pop("estimator")
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", create_model(estimator_name, **params,
                                   random_state=config["project"]["random_state"])),
    ])
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    with mlflow.start_run():
        mlflow.log_param("estimator", estimator_name)
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics = {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
        }
        mlflow.log_metrics(metrics)
        artifact_path = ROOT / settings.model_path
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "pipeline": model,
            "model_version": settings.model_version,
            "feature_columns": list(X.columns),
            "target": config["data"]["target"],
            "metrics": metrics,
        }
        joblib.dump(bundle, artifact_path)
        mlflow.sklearn.log_model(model, artifact_path="model")
        report_path = ROOT / "artifacts/reports/latest_training_metrics.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        logger.info("Training complete: %s", metrics)
    return metrics

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(train(), indent=2))
