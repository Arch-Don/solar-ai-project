import joblib

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


DEPLOYMENT_FEATURES = [
    "SiteKey",
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "Hour",
    "AirTemperature",
    "ApparentTemperature",
    "DewPointTemperature",
    "RelativeHumidity",
    "WindSpeed",
    "Hour_sin",
    "Hour_cos",
    "Month_sin",
    "Month_cos",
]


def train_deployment_model(
    X_train,
    y_train,
    X_validation,
    y_validation
):
    """
    Train the simplified XGBoost model
    intended for application deployment.
    """

    X_train = X_train[DEPLOYMENT_FEATURES]
    X_validation = X_validation[DEPLOYMENT_FEATURES]

    model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_validation, y_validation)
        ],
        verbose=False
    )

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(
        y_validation,
        predictions
    )

    rmse = mean_squared_error(
        y_validation,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_validation,
        predictions
    )

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    return model, metrics


def save_deployment_model(model, path):
    """
    Save the deployment model.
    """

    joblib.dump(model, path)