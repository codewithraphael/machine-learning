from src.models.predict import predict_one, load_model_bundle
from src.utils.config import get_settings

class InferenceService:
    def __init__(self):
        self.bundle = load_model_bundle()

    def predict(self, payload: dict) -> tuple[float, str]:
        value = predict_one(payload, self.bundle)
        version = self.bundle.get("model_version", get_settings().model_version)
        return max(0.0, value), str(version)
