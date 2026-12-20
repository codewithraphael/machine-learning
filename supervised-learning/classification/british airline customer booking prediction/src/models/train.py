from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as imbpipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

import mlflow
import mlflow.sklearn

from src.configs.config import RANDOM_STATE , MLRUNS_DIR


def train_models(x_train, y_train, preprocessor):
    
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    tracking_db = MLRUNS_DIR.parent / 'mlflow.db'
    mlflow.set_tracking_uri(f'sqlite:///{tracking_db.as_posix()}')

    experiment_name = 'British Airline Customer Booking Prediction'
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=MLRUNS_DIR.resolve().as_uri()
        )
    mlflow.set_experiment(experiment_name)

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
        'XGBOOST CLASSIFIER': XGBClassifier(
            n_estimator=200,
            max_depth=5,
            learning_rate=0.1,
            random_state = RANDOM_STATE
        )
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

        with mlflow.start_run(run_name=name):
            pipe.fit(x_train, y_train)

            mlflow.log_params(model.get_params())
            mlflow.sklearn.log_model(
                pipe,
                name='model',
                skops_trusted_types=[
                    'imblearn.over_sampling._smote.base.SMOTE',
                    'imblearn.pipeline.Pipeline'
                ]
            )

            trained_models[name] = pipe

    return trained_models