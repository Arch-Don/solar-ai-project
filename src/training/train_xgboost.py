from xgboost import XGBRegressor


def train_xgboost(
    X_train,
    y_train,
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
):
    """
    Train an XGBoost regression model.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Training features.

    y_train : pandas.Series
        Training target.

    n_estimators : int
        Number of boosting trees.

    max_depth : int
        Maximum depth of each tree.

    learning_rate : float
        Step size used during boosting.

    subsample : float
        Fraction of training rows used by each tree.

    colsample_bytree : float
        Fraction of features used by each tree.

    random_state : int
        Random seed for reproducibility.

    n_jobs : int
        Number of CPU threads.

    Returns
    -------
    XGBRegressor
        Trained XGBoost model.
    """

    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=n_jobs
    )

    model.fit(
        X_train,
        y_train
    )

    return model