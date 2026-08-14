import joblib
import pandas as pd


MODEL_PATH = "models/deployment_xgboost.pkl"

model = joblib.load(MODEL_PATH)


FEATURES = [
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


def predict(data):
    """
    Make a solar-generation prediction.
    """

    df = pd.DataFrame([data])

    X = df[FEATURES]

    prediction = model.predict(X)[0]

    # Solar generation cannot be negative
    prediction = max(0, prediction)

    return float(prediction)