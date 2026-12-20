import mlflow

import mlflow.sklearn

from src.configs.config import MLRUNS_DIR


def init_tracking():

    '''
    initalizing mlflow for experimantal tracking
    '''

    mlflow.set_tracking_uri(
        MLRUNS_DIR
    )
    mlflow.set_experiment(
        'British Airline Customer Booking Prediction'
    )
    