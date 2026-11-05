import logging
import pandas as pd
from fastapi import FastAPI,HTTPException
from database import SessionLocal, PredictionHistory,engine, Base
from prediction import predict_engine_status

# Create FastAPI application
app = FastAPI(
    title="Intelligent Predictive Maintenance API",
    description="API for predicting remaining useful life and engine failure risk",
    version="1.0.0"
)

Base.metadata.create_all(bind=engine)
logger = logging.getLogger(__name__)


# First API endpoint
@app.get("/")
def home():
    return {
        "message": "Predictive Maintenance API is running!"
    }



from pydantic import BaseModel, Field, ConfigDict


class EngineInput(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False
    )

    engine_id: int = Field(gt=0)
    cycle: float = Field(gt=0)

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
    sensor_21: float



@app.post("/test-input")
def test_input(data: EngineInput):

    return {
        "message": "Engine data received successfully",
        "engine_id": data.engine_id,
        "cycle": data.cycle
    }

@app.post("/predict")
def predict(data: EngineInput):

    # Convert input data into DataFrame
    engine_data = pd.DataFrame([data.model_dump()])

    # Generate predictions
    try:
        predictions = predict_engine_status(engine_data)

    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )

    # Determine maintenance status
    rf_status = (
        "Failure Soon"
        if predictions["Random_Forest_RUL"] <= 30
        else "Normal"
    )

    ann_status = (
        "Failure Soon"
        if predictions["ANN_RUL"] <= 30
        else "Normal"
    )

    # Save prediction history in SQLite
    db = SessionLocal()

    try:
        record = PredictionHistory(
            engine_id=data.engine_id,
            cycle=data.cycle,

            rf_rul=predictions["Random_Forest_RUL"],
            rf_failure_probability=predictions[
                "Random_Forest_Failure_Probability"
            ],

            ann_rul=predictions["ANN_RUL"],
            ann_failure_probability=predictions[
                "ANN_Failure_Probability"
            ],

            rf_status=rf_status,
            ann_status=ann_status
        )

        db.add(record)
        db.commit()

    except Exception:
        db.rollback()
        logger.exception("Failed to save prediction history")
        raise HTTPException(
            status_code=500,
            detail="Failed to save prediction history"
        )

    finally:
        db.close()

    # Return prediction response
    return {
        "engine_id": data.engine_id,
        "predictions": predictions,
        "maintenance_status": {
            "Random_Forest": rf_status,
            "ANN": ann_status
        }
    }


@app.get("/history")
def get_prediction_history():

    db = SessionLocal()

    try:
        records = (
            db.query(PredictionHistory)
            .order_by(PredictionHistory.id.desc())
            .all()
        )

        return [
            {
                "id": record.id,
                "engine_id": record.engine_id,
                "cycle": record.cycle,
                "rf_rul": record.rf_rul,
                "rf_failure_probability": record.rf_failure_probability,
                "ann_rul": record.ann_rul,
                "ann_failure_probability": record.ann_failure_probability,
                "rf_status": record.rf_status,
                "ann_status": record.ann_status
            }
            for record in records
        ]

    finally:
        db.close()


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Predictive Maintenance API is working"
    }