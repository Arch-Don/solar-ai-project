import joblib
from pathlib import Path


def save_model(model, feature_columns):

    project_root = Path(__file__).resolve().parents[2]

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    model_path = models_dir / "xgboost_final.pkl"
    features_path = models_dir / "feature_columns.pkl"

    joblib.dump(model, model_path)
    joblib.dump(feature_columns, features_path)

    print("Model saved successfully.")
    print(f"Model: {model_path}")
    print(f"Features: {features_path}")