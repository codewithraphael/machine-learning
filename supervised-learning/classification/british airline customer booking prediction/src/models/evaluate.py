from sklearn.model_selection import StratifiedKFold, cross_val_score

from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    roc_auc_score, 
    roc_curve, 
    confusion_matrix)

from src.configs.config import RANDOM_STATE


def evaluate_models(x_train, x_test, y_train, y_test, name, pipe):

    y_pred = pipe.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    cv = cross_val_score(
        pipe,
        x_train,
        y_train,
        scoring='roc_auc'
    )

    y_prob = None
    roc_score = None
    desc_scores = None
    feature_importances = None

    try:
        if hasattr(pipe, 'predict_proba'):
            y_prob = pipe.predict_proba(x_test)[:, 1]
            roc_score = roc_auc_score(y_test, y_prob)
    except Exception as e:
        raise ValueError

    