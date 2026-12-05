from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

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

    model = trained_models[name]  # Get the specified model from the trained models

    param_dist = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [None, 10, 20, 30],
        'model__learning_rate': [0.01, 0.1, 0.2],
        'model__subsample': [0.6, 0.8, 1.0],
        'model__colsample_bytree': [0.6, 0.8, 1.0],
        'model__gamma': [0, 0.1, 0.2],
        'model__reg_alpha': [0, 0.1, 0.5],
        'model__reg_lambda': [1, 1.5, 2],
        'model__min_child_weight': [1, 5, 10]
    }

    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=N_ITER,
        scoring='roc_auc',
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
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    try:
        if hasattr(best_model, 'predict_proba'):
            y_proba = best_model.predict_proba(X_test)
            roc_score = roc_auc_score(
                y_test,
                y_proba,
                multi_class='ovr',
                average='weighted'
            )
        else:
            roc_score = None
    except Exception as e:
        print(f'Error occurred while calculating ROC-AUC: {e}')
        roc_score = None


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