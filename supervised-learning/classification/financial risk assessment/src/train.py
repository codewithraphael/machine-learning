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
            max_depth=8,
            random_state=RANDOM_STATE,
        ),
        'K-NEIGHBORS CLASSIFIER': KNeighborsClassifier(
            n_neighbors=5
        ),
        'RANDOM FOREST CLASSIFIER': RandomForestClassifier(
            n_estimators=50,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        ),
        'XGBOOST CLASSIFIER': XGBClassifier(
            n_estimators=50,
            max_depth=3,
            learning_rate=0.1,
            tree_method='hist',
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