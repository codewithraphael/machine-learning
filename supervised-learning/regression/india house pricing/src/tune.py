from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV

from xgboost import XGBRegressor

from config import RANDOM_STATE


def tune_models(pipes, x_train, y_train, x_test, y_test, n_iter=10, cv=5):
    """Return fitted randomized searches for the three regression models."""
    if getattr(y_train, "ndim", 1) == 2 and y_train.shape[1] == 1:
        y_train = y_train.iloc[:, 0]
    if getattr(y_test, "ndim", 1) == 2 and y_test.shape[1] == 1:
        y_test = y_test.iloc[:, 0]

    model_configs = {
        "XGBOOST REGRESSOR": (
            XGBRegressor(
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [3, 4, 6],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__min_child_weight": [1, 3, 5],
                "model__reg_lambda": [1, 5, 10],
            },
        ),
        "GRADIENT BOOSTING REGRESSOR": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [1, 2, 4],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__max_features": [None, "sqrt", 0.7],
            },
        ),
        "RANDOM FOREST REGRESSOR": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [None, 10, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [1.0, "sqrt", 0.7],
            },
        ),
    }

    cv_splitter = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    tuned_models = {}

    for name, (model, param_distributions) in model_configs.items():
        if name not in pipes:
            raise ValueError(f"pipes must contain a '{name}' pipeline")
        pipe = pipes[name]
        if "preprocessor" not in pipe.named_steps or "model" not in pipe.named_steps:
            raise ValueError(f"the '{name}' pipeline must contain 'preprocessor' and 'model' steps")

        model_pipe = clone(pipe).set_params(model=model)
        search = RandomizedSearchCV(
            estimator=model_pipe,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring="neg_mean_absolute_error",
            cv=cv_splitter,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
        )
        search.fit(x_train, y_train)
        tuned_models[name] = search

        train_score = search.best_estimator_.score(x_train, y_train)
        test_score = search.best_estimator_.score(x_test, y_test)

        print(f"\n===== TUNED {name} =====")
        print(f"Best CV MAE: {-search.best_score_:,.2f}")
        print(f"Train R2: {train_score:.3f}")
        print(f"Test R2: {test_score:.3f}")
        print(f"Best parameters: {search.best_params_}")

    return tuned_models