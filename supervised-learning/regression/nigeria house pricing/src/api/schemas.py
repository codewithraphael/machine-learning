from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

class HouseFeatures(BaseModel):
    city: str = Field(min_length=2, max_length=80)
    neighborhood: str = Field(min_length=2, max_length=100)
    property_type: str = Field(min_length=2, max_length=50)
    bedrooms: int = Field(ge=0, le=20)
    bathrooms: int = Field(ge=1, le=20)
    area_sqm: float = Field(gt=10, le=5000)
    furnishing: str = Field(min_length=2, max_length=50)
    has_parking: int = Field(ge=0, le=1)
    property_age: int = Field(ge=0, le=150)

class PredictionResponse(BaseModel):
    prediction_id: int
    predicted_monthly_rent_ngn: float
    currency: str = "NGN"
    model_version: str
    disclaimer: str = "Educational estimate from a demo model; not a market valuation."

class PredictionHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    city: str
    property_type: str
    predicted_rent_ngn: float
    model_version: str
    created_at: datetime
