from pathlib import Path

import sqlite3
from datetime import datetime

import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel

from tensorflow.keras.models import load_model



app = FastAPI(
    title="Intelligent Predictive Maintenance API",
    description="Predict engine Remaining Useful Life and failure risk",
    version="1.0.0"
)

print("FastAPI application initialized successfully!")



BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "predictions.db"

def create_database():

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            cycle REAL,
            predicted_rul_rf REAL,
            failure_rf INTEGER,
            predicted_rul_ann REAL,
            failure_ann INTEGER,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


# Load Random Forest models
rf_model = joblib.load(
    MODEL_DIR / "random_forest_regressor.pkl"
)

rf_classifier = joblib.load(
    MODEL_DIR / "random_forest_classifier.pkl"
)

# Load ANN models
ann_model = load_model(
    MODEL_DIR / "ann_regressor.keras"
)

ann_classifier = load_model(
    MODEL_DIR / "ann_classifier.keras"
)

# Load scaler
scaler = joblib.load(
    MODEL_DIR / "scaler.pkl"
)

print("All five models loaded successfully!")


class EngineInput(BaseModel):
    cycle: float

    setting_1: float
    setting_2: float
    setting_3: float

    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float

feature_columns = [
    "cycle",
    "setting_1", "setting_2", "setting_3",
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]


@app.post("/predict")
def predict_engine(data: EngineInput):

    input_data = np.array([[
        getattr(data, feature)
        for feature in feature_columns
    ]])

    # Random Forest predictions
    rf_rul = rf_model.predict(input_data)[0]
    rf_failure = rf_classifier.predict(input_data)[0]

    # ANN predictions
    scaled_data = scaler.transform(input_data)

    ann_rul = ann_model.predict(
        scaled_data, verbose=0
    )[0][0]
    print("Input data shape:", input_data.shape)
    print("Scaled data shape:", scaled_data.shape)
    print("Scaled data:", scaled_data)
    print("ANN raw RUL prediction:", ann_rul)

    
    ann_failure_prob = ann_classifier.predict(
        scaled_data, verbose=0
    )[0][0]
    print("Raw ANN failure score:", ann_failure_prob)
    ann_failure = int(ann_failure_prob >= 0.5)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            cycle,
            predicted_rul_rf,
            failure_rf,
            predicted_rul_ann,
            failure_ann,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        data.cycle,
        float(rf_rul),
        int(rf_failure),
        float(ann_rul),
        ann_failure,
        datetime.now().isoformat()
    ))

    conn.commit()
    conn.close()
    print("Prediction successfully saved to SQLite!")
    return {
        "random_forest": {
            "predicted_rul": round(float(rf_rul), 2),
            "failure_soon": int(rf_failure)
        },
        "ann": {
            "predicted_rul": round(float(ann_rul), 2),
            "failure_soon": ann_failure,
            "failure_score": float(ann_failure_prob)
        }
    }


create_database()

print("SQLite database initialized successfully!")

@app.get("/history")
def get_prediction_history():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    conn.close()

    return [dict(record) for record in records]

print("API database path:", DB_PATH.resolve())