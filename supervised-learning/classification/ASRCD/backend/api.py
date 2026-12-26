from fastapi import FastAPI
from models import ASRCD

from pathlib import Path

import joblib

BASE_DIR = Path(__file__).resolve().parent.parent

HARM_CATEGORY_MODEL_PATH = BASE_DIR / 'models' / 'harm_category.joblib'
RESPONSE_CLASS_MODEL_PATH = BASE_DIR / 'models' / 'response_class.joblib'
RISK_LEVEL_MODEL_PATH = BASE_DIR / 'models' / 'risk_level.joblib'

models_path = {
    'harm_category': joblib.load(HARM_CATEGORY_MODEL_PATH),
    'response_class': joblib.load(RESPONSE_CLASS_MODEL_PATH),
    'risk_level': joblib.load(RISK_LEVEL_MODEL_PATH)
}

app = FastAPI(
    title='ASRCD',
    description='AI Safety Response Classification Evaluation',
    version='0.1.0'
)


@app.get('/api')
def root():
    return {
        'model api is live'
    }

@app.post('/api/predict')
def predict(data: ASRCD):

    query = [data.query]

    return {
        name: str(model.predict(query)[0])
        for name, model in models_path.items()
    }
