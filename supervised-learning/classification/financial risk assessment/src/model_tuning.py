from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)
import numpy as np

from config import RANDOM_STATE, N_ITER

def tune_model(trained_models, X_train, y_train, name='XGBOOST CLASSIFIER'):

    '''
    hyperparameter tuning for a given model using RandomizedSearchCV.

    Parameters:
    - model: The machine learning model to be tuned.
    - param_distributions: A dictionary containing the hyperparameter distributions to sample from.
    - X_train: The training features.
    - y_train: The training labels.
    - cv: The number of cross-validation folds (default is 5).
    - n_iter: The number of parameter settings that are sampled (default is 50).
    - scoring: The scoring metric to evaluate the models (default is 'roc_auc').
    - random_state: The random state for reproducibility (default is 42).

    Returns:
    - best_model: The best model with the optimal hyperparameters.
    - best_params: The optimal hyperparameter values.
    '''

    if name not in trained_models:
        raise KeyError(
            f'Model "{name}" was not trained. '
            f'Available models: {", ".join(trained_models)}'
        )

    model = trained_models[name]

    param_dist = {
        'model__n_estimators': [50, 75],
        'model__max_depth': [3, 4, 5],
        'model__learning_rate': [0.05, 0.1],
        'model__subsample': [0.8, 1.0],
        'model__colsample_bytree': [0.8, 1.0],
        'model__gamma': [0, 0.1],
        'model__reg_alpha': [0, 0.1],
        'model__reg_lambda': [1, 1.5],
        'model__min_child_weight': [1, 3],
        'model__n_jobs': [1]
    }

    n_iter = min(N_ITER, 8)
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring='roc_auc_ovr',
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    random_search.fit(X_train, y_train)
    best_model = random_search.best_estimator_
    best_params = random_search.best_params_
    best_score = random_search.best_score_

    print(f'Best Parameters for {name}: {best_params}')
    print(f'Best ROC-AUC Score for {name}: {best_score:.4f}')

    return best_model, best_params


def evaluate_tuned_model(best_model, X_test, y_test, name='XGBOOST CLASSIFIER'):
    """
    Evaluate the tuned model on the test set.

    Parameters:
    - model: The tuned machine learning model.
    - X_test: The test features.
    - y_test: The test labels.

    Returns:
    - metrics: A dictionary containing evaluation metrics.
    """

    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    roc_score = None
    if hasattr(best_model, 'predict_proba'):
        y_proba = best_model.predict_proba(X_test)
        class_count = len(np.unique(y_test))

        if class_count == 2:
            roc_score = roc_auc_score(
                y_test,
                y_proba[:, 1]
            )
        elif class_count > 2:
            roc_score = roc_auc_score(
                y_test,
                y_proba,
                multi_class='ovr',
                average='weighted'
            )

    print(f'Evaluation Metrics for {name}:')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Classification Report:\n{report}')
    print(f'Confusion Matrix:\n{cm}')

    if roc_score is not None:
        print(f'ROC-AUC Score: {roc_score:.4f}')

    metrics = {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'roc_auc_score': roc_score
    }

    return metrics