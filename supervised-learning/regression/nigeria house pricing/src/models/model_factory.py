from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor

def create_model(name: str = "random_forest", random_state: int = 42, **params):
    models = {
        "random_forest": RandomForestRegressor,
        "extra_trees": ExtraTreesRegressor,
        "hist_gradient_boosting": HistGradientBoostingRegressor,
    }
    if name not in models:
        raise ValueError(f"Unknown estimator '{name}'. Choose from {list(models)}")
    if name == "hist_gradient_boosting":
        params.pop("n_jobs", None)
    return models[name](random_state=random_state, **params)
