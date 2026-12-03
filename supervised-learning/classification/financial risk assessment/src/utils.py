import joblib
from pathlib import Path

from config import MODELS_PATH


def save_model(trained_models):

	"""
	Save the trained models to disk.

	Parameters:
	- trained_models: A dictionary containing the trained models.
	"""
	MODELS_PATH.mkdir(parents=True, exist_ok=True)

	for name, model in trained_models.items():
		model = trained_models['XGBOOST CLASSIFIER']
		model_path = MODELS_PATH / f"{name.replace(' ', '_').lower()}.joblib"
		joblib.dump(model, model_path)

