from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as imbpipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

import mlflow

from src.configs.config import RANDOM_STATE , MLRUNS_DIR


def train_models(x_train, y_train, preprocessor):

    models = {
        'LOGISTIC REGRESSION': LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        'RANDOMFOREST CLASSIFIER': RandomForestClassifier(
            n_estimators=200,
            criterion='gini',
            min_samples_leaf=1,
            max_features='sqrt',
            class_weight='balanced',
            random_state=RANDOM_STATE
        ),
        'GRADIENT BOOSTING CLASSIFIER': GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        'DECISION TREE CLASSIFIER': DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        'KNEIGHBORS CLASSIFIER': KNeighborsClassifier(
            n_neighbors=5
        ),
        'XGBOOST CLASSIFIER': XGBClassifier()
    }

    trained_models = {}

    for name, model in models.items():
        pipe = imbpipeline(
            [

                (
                    'preprocessor',
                    preprocessor
                ),

                (
                    'smote',
                    SMOTE(
                        sampling_strategy='auto',
                        random_state=RANDOM_STATE,
                        k_neighbors=5
                    )
                ),

                (
                    'model',
                    model
                )
            ]
        )

        with mlflow.run():

            mlflow.set_tracking_uri(
                MLRUNS_DIR
            )
            mlflow.set_experiment(
                'British Airline Customer Booking Prediction'
            )   

            pipe.fit(x_train, y_train)

            trained_models[name] = pipe

    return trained_models