import mlflow

from src.configs.config import MLRUNS_DIR


def init_tracking():
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_db = MLRUNS_DIR.parent / 'mlflow.db'
    mlflow.set_tracking_uri(f'sqlite:///{tracking_db.as_posix()}')

    experiment_name = 'British Airline Customer Booking Prediction'
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=MLRUNS_DIR.resolve().as_uri()
        )
    mlflow.set_experiment(experiment_name)
    