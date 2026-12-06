from functools import lru_cache
from src.services.inference import InferenceService
from src.services.cache import PredictionCache

@lru_cache
def get_inference_service() -> InferenceService:
    return InferenceService()

@lru_cache
def get_prediction_cache() -> PredictionCache:
    return PredictionCache()
