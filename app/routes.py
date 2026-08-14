from flask import Blueprint, request, jsonify
import pandas as pd
import joblib

from src.prediction.prediction import predict


api = Blueprint("api", __name__)


model = joblib.load("models/xgboost_model.pkl")


FEATURES = [
    "CampusKey",
    "SiteKey",
    "Year",
    "Month",
    "Day",
    "Hour",
    "DayOfWeek",
    "NighttimeImputed",
    "Hour_sin",
    "Hour_cos",
    "Month_sin",
    "Month_cos",
    "SolarGeneration_Lag_1",
    "SolarGeneration_Lag_4",
    "SolarGeneration_Lag_16",
    "SolarGeneration_Lag_96",
    "SolarGeneration_Lag_672",
    "SolarGeneration_RollingMean_4",
    "SolarGeneration_RollingStd_4",
    "Temperature_Humidity_Interaction",
    "WindSpeed",
    "RelativeHumidity",
    "DewPointTemperature",
    "AirTemperature",
    "ApparentTemperature"
]


@api.route("/predict", methods=["POST"])
def prediction():

    data = request.get_json()

    if not data:
        return jsonify({
            "error": "No input data provided"
        }), 400

    missing_features = [
        feature for feature in FEATURES
        if feature not in data
    ]

    if missing_features:
        return jsonify({
            "error": "Missing required features",
            "missing_features": missing_features
        }), 400

    X = pd.DataFrame(
        [[data[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    prediction_result = predict(model, X)

    return jsonify({
        "predicted_solar_generation": float(
            prediction_result.iloc[0]
        )
    })