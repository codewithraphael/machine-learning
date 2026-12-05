from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

from sklearn.pipeline import Pipeline

from config import RANDOM_STATE

import warnings
warnings.filterwarnings("ignore")

def train_model(transformer, X_train, y_train):

    models = {

        'LOGISTIC REGRESSION': LogisticRegression(
            max_iter=1000, 
            class_weight='balanced', 
            random_state=RANDOM_STATE
        ),
        'DECISION TREE CLASSIFIER': DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        'K-NEIGHBORS CLASSIFIER': KNeighborsClassifier(
            n_neighbors=5
        ),
        'RANDOM FOREST CLASSIFIER': RandomForestClassifier(random_state=RANDOM_STATE, 
                                                           class_weight='balanced'
        ),
        'XGBOOST CLASSIFIER': XGBClassifier(
            random_state=RANDOM_STATE, 
            eval_metric='mlogloss', 
            n_jobs=1
        )
    }

    trained_models = {}

    for name, model in models.items():

        pipe = Pipeline([
            ('transformer', transformer),
            ('model', model)
        ])

        pipe.fit(X_train, y_train)
        trained_models[name] = pipe

    return trained_models