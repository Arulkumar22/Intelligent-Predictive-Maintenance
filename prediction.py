import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from tensorflow.keras.models import load_model


# Project model directory
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# Feature columns used during training
feature_columns = [
    "cycle",
    "setting_1", "setting_2", "setting_3",
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]


scaler = joblib.load(MODEL_DIR / "scaler.pkl")

regressor = joblib.load(MODEL_DIR / "rf_regressor.pkl")

classifier = joblib.load(MODEL_DIR / "rf_classifier.pkl")


# Load ANN models
ann_regressor = load_model(MODEL_DIR / "ann_regressor.keras")
ann_classifier = load_model(MODEL_DIR / "ann_classifier.keras")


# Prediction function
def predict_engine_status(engine_data):

    latest_data = (
        engine_data
        .sort_values("cycle")
        .tail(1)
    )

    X_input = latest_data[feature_columns]
    X_scaled = scaler.transform(X_input)

    predicted_rul = regressor.predict(X_scaled)[0]
    failure_probability = classifier.predict_proba(X_scaled)[0][1]

    X_ann = np.asarray(X_scaled, dtype=np.float32)

    ann_rul = ann_regressor.predict(X_ann, verbose=0)[0][0]

    ann_failure_probability = ann_classifier.predict(
        X_ann, verbose=0
    )[0][0]

    return {
        "Random_Forest_RUL": round(float(predicted_rul), 2),
        "Random_Forest_Failure_Probability": round(float(failure_probability), 4),
        "ANN_RUL": round(float(ann_rul), 2),
        "ANN_Failure_Probability": round(float(ann_failure_probability), 4)
    }