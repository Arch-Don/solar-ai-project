from flask import Blueprint, request, jsonify
import pandas as pd
import joblib
from pathlib import Path
import sys
sys.path.append(str(Path.cwd().parent))
from src.prediction.prediction import predict


api = Blueprint("api", __name__)


# Load model once when Flask starts
model = joblib.load("models/xgboost_model.pkl")


@api.route("/predict", methods=["POST"])
def prediction():

    data = request.get_json()

    X = pd.DataFrame([data])

    prediction_result = predict(model, X)

    return jsonify({
        "predicted_solar_generation": float(prediction_result.iloc[0])
    })