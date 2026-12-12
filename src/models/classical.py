"""Classical regressors over wafer-stage statistics."""


def create_regressor(name, config, seed, quick):
    if name == "mean":
        from sklearn.dummy import DummyRegressor

        return DummyRegressor(strategy="mean")
    if name in ("linear", "ridge"):
        from sklearn.linear_model import LinearRegression, Ridge

        return LinearRegression() if name == "linear" else Ridge(alpha=10.0)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=12 if quick else 300, min_samples_leaf=2,
                                     max_features=0.7, n_jobs=config["threads"], random_state=seed)
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(n_estimators=15 if quick else 400, max_depth=4, learning_rate=0.05,
                            subsample=0.85, colsample_bytree=0.8, tree_method="hist",
                            objective="reg:squarederror", n_jobs=config["threads"], random_state=seed)
    raise ValueError(f"Unknown regressor: {name}")
