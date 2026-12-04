import joblib

from config import MODELS_PATH

def save_model(trained_models, name='XGBOOST CLASSIFIER'):

	"""
	Save the trained models to disk.

	Parameters:
	- trained_models: A dictionary containing the trained models.
	"""

	model = trained_models[name]  # Save the specified model
	model_path = MODELS_PATH / f"{name.replace(' ', '_').lower()}.joblib"
	joblib.dump(model, model_path)