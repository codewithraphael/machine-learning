from sqlalchemy import select
from sqlalchemy.orm import Session
from src.database.models import PredictionRecord

def save_prediction(db: Session, payload: dict, rent: float, model_version: str):
    record = PredictionRecord(
        city=payload["city"], property_type=payload["property_type"],
        predicted_rent_ngn=rent, model_version=model_version
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record

def list_predictions(db: Session, limit: int = 50):
    return list(db.scalars(select(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(limit)))
