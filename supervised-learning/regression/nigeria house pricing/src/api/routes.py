from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from src.api.schemas import HouseFeatures, PredictionResponse, PredictionHistoryItem
from src.api.dependencies import get_inference_service, get_prediction_cache
from src.database.connection import get_db
from src.database.repository import save_prediction, list_predictions
from src.services.inference import InferenceService
from src.services.cache import PredictionCache

router = APIRouter()

@router.post("/predict", response_model=PredictionResponse)
def predict(
    features: HouseFeatures,
    request: Request,
    db: Session = Depends(get_db),
    inference: InferenceService = Depends(get_inference_service),
    cache: PredictionCache = Depends(get_prediction_cache),
):
    payload = features.model_dump()
    cached = cache.get(payload)
    if cached:
        return cached
    try:
        rent, version = inference.predict(payload)
        record = save_prediction(db, payload, rent, version)
        result = {
            "prediction_id": record.id,
            "predicted_monthly_rent_ngn": round(rent, 2),
            "currency": "NGN",
            "model_version": version,
            "disclaimer": "Educational estimate from a demo model; not a market valuation.",
        }
        cache.set(payload, result)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Prediction service failed") from exc

@router.get("/predictions", response_model=list[PredictionHistoryItem])
def history(limit: int = 50, db: Session = Depends(get_db)):
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
    return list_predictions(db, limit)
