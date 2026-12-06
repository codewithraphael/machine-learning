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

    """Tune a model pipeline with a resource-limited randomized search.

    Parameters:
    - trained_models: Fitted model pipelines keyed by model name.
    - X_train: Training features.
    - y_train: Training labels.
    - name: The pipeline key to tune.

    Returns:
    - best_model: The pipeline with the best sampled parameters.
    - best_params: The best sampled parameter values.
    """

    if name not in trained_models:
        raise KeyError(
            f'Model "{name}" was not trained. '
            f'Available models: {", ".join(trained_models)}'
        )

    model = trained_models[name]

    param_dist = {
        'model__n_estimators': [25, 50],
        'model__max_depth': [5, 10],
        'model__learning_rate': [0.1],
        'model__subsample': [0.8],
        'model__colsample_bytree': [0.8],
        'model__gamma': [0],
        'model__reg_alpha': [0, 0.1],
        'model__reg_lambda': [1],
        'model__min_child_weight': [3, 5],
        'model__tree_method': ['hist'],
        'model__n_jobs': [1]
    }

    n_iter = max(1, min(N_ITER, 4))
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring='roc_auc_ovr',
        cv=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        pre_dispatch=1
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