import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score

from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    roc_auc_score, 
    roc_curve, 
    confusion_matrix)

import mlflow

from src.configs.config import RANDOM_STATE, THRESHOLD


def evaluate_models(x_train, x_test, y_train, y_test, name, pipe):

    '''
    model evaluation metrics

    args:
        - x_train: pd.Dataframe
        - x_test: pd.Dataframe
        - y_train: pd.Dataframe
        - y_test: pd.Dataframe
        - name: model (pipe) dictionary names
        - pipe: model training pipeline

    checks:
        - training scores
        - accuracy
        - confusion matrix
        - classification report
        - cross validation

    returns:
        - metrics
    '''
    proba = pipe.predict_proba(x_test)[:, 1]
    y_pred = (proba >= THRESHOLD).astype(int)

    train_score = pipe.score(x_train, y_train)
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
        scoring='recall'
    )

    y_prob = None
    roc_score = None
    decision_score = None
    feature_importances = None

    ''' prediction probabilities '''

    try:
        if hasattr(pipe, 'predict_proba'):
            y_prob = pipe.predict_proba(x_test)[:, 1]
            roc_score = roc_auc_score(y_test, y_prob)

    except Exception as e:
        y_prob = None
        roc_score = None

        raise AttributeError(f'error calculating predicted probabilities and roc auc: {e}')

    ''' decision function '''

    try:
        if hasattr(pipe, 'decision_function'):
            decision_score = pipe.decision_function(x_test)

    except Exception as e:
        decision_score = None

        raise AttributeError(f'error calculating decision function: {e}')

    ''' feature importances '''

    try:
        if hasattr(pipe, 'feature_importances_'):
            feature_names = pipe.named_steps['preprocessor'].get_feature_names_out()
            importances = pipe.feature_importances_

            feature_importances = pd.DataFrame({
                'Features': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)

        elif hasattr(pipe, 'coef_'):
            feature_names = pipe.named_steps['preprocessor'].get_feature_names_out()
            importances = np.abs(pipe.coef_).mean(axis=0)

            feature_importances = pd.DataFrame({
                'Features': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)  

        else:
            feature_importances = 'feature importances not available for this model'  

    except Exception as e:
        feature_importances = None

        raise AttributeError(f'error calculating feature and coef importances: {e}')


    print('='*80)
    print(f'\n{name}')
    print('='*80)

    print(f'\n ===== TRAINING SCORE ===== \n {train_score:.3f}')
    print(f'\n ===== TEST SCORE (ACCURACY) ===== \n {accuracy:.3f}')

    if y_prob is not None:
        print(f'\n ===== PREDICTION PROBABILITIES ===== \n {y_prob}')

    if roc_score is not None:
        print(f'\n ===== RECEIVER OPERATING CHARACTERISTICS CURVE SCORE ===== \n {roc_score}')

    if decision_score is not None:
        print(f'\n ===== DECISION SCORES ===== \n {decision_score}')

    if feature_importances is not None:
        print(f'\n ===== FEATURE IMPORTANCES ===== \n {feature_importances}')

    print(f'\n ===== CROSS VALIDATION SCORE ===== \n {cv}')
    print(f'\n ===== CONFUSION MATRIX ===== \n {cm}')
    print(f'\n ===== CLASSIFICATION REPORT ===== \n {report}')