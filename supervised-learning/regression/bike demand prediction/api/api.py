import pandas as pd

import joblib
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel



PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / 'models'

model = joblib.load(MODEL_PATH / 'best_model.joblib')

app = FastAPI()

class BikeDemand(BaseModel):

    season: int
    year: int
    month: int
    hour: int
    is_holiday: int
    weekday: int
    is_workingday: int
    weather_condition: int
    temp: float
    atemp: float
    humidity: float
    windspeed: float
    casual: int
    registered: int



@app.get('/home') # retrieve information from server
def root():
    return { 'message': 'hour bike demand api is live'}



@app.get('/about') # about project
def about():
    return {
        'project': 'bike demand prediction api',
        'version': '1.0'
    }



@app.post('/predict')
async def predict(data: BikeDemand):

    features = pd.DataFrame([
        data.model_dump()
    ])

    prediction = model.predict(features)

    return {
        'predicted rent': int(prediction[0])
    }