# Intelligent Predictive Maintenance System

An AI-based predictive maintenance project that estimates the Remaining Useful Life (RUL) of aircraft engines and identifies potential failure risk using machine learning and deep learning models.

## Project Overview

This project uses the NASA C-MAPSS FD001 dataset to predict engine degradation and support proactive maintenance decisions.

It includes:
- Data preprocessing and exploratory data analysis
- Remaining Useful Life (RUL) calculation
- Failure classification
- Machine learning and deep learning models
- FastAPI prediction service
- SQLite prediction history storage
- Streamlit Dashboard.

## Models Used

| Model | Task |
|---|---|
| Random Forest Classifier | Predict failure risk |
| Random Forest Regressor | Estimate RUL |
| ANN Classifier | Predict failure risk |
| ANN Regressor | Estimate RUL |

## Model Evaluation

Test-set results:

| Model | Metric | Score |
|---|---|---:|
| Random Forest Classifier | Accuracy | 94% |
| Random Forest Regressor | MAE | 12.22 cycles |
| ANN Classifier | Accuracy | 94% |
| ANN Regressor | MAE | 11.94 cycles |

## API Features

The FastAPI application provides:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | API health check |
| POST | `/test-input` | Validate engine input |
| POST | `/predict` | Predict RUL and failure risk |
| GET | `/history` | Retrieve saved predictions |

The `/predict` endpoint accepts one engine sensor reading, returns predictions from both model types, assigns a maintenance status using an RUL threshold of 30 cycles, and stores the result in SQLite.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- FastAPI
- SQLAlchemy
- SQLite
- Matplotlib and Seaborn
- Streamlit Dashboard.
- Postman

## Project Structure

```text
Predictive_Maintenance/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── rf_classifier.pkl
│   ├── rf_regressor.pkl
│   ├── ann_classifier.keras
│   ├── ann_regressor.keras
│   ├── scaler.pkl
│   └── config.pkl
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
│
├── main.py
├── prediction.py
├── database.py
├── predictive_maintenance.db
└── README.md
```

## Run Locally

### 1. Install dependencies

```bash
uv sync
```

If you do not have a `pyproject.toml` and `uv.lock` yet, create them or install the required packages using your environment's package manager.

### 2. Start the API

```bash
uv run uvicorn main:app --reload
```

### 3. Test with Postman

Base URL:

```text
http://127.0.0.1:8000
```

Use the `/health`, `/predict`, and `/history` endpoints to test the application.

## Dataset

NASA C-MAPSS Turbofan Engine Degradation Simulation dataset, FD001.

Dataset source: [NASA Prognostics Center of Excellence](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

## Important Notes

- RUL predictions are capped at 125 cycles.
- "Failure Soon" is assigned when predicted RUL is 30 cycles or less.
- Failure probabilities are model outputs and have not been calibrated.
- Predictions are based on the supplied sensor reading; the current API does not accept a complete time-series history in one request.

## Future Improvements

- Add complete engine-history input support.
- Calibrate failure probabilities.
- Add Docker deployment.
- Deploy the API to a cloud platform.
- Add real-time sensor data integration.

## Technology Description
- Streamlit — frontend dashboard
- FastAPI — backend API
- SQLite — prediction history database
- Scikit-learn and TensorFlow — ML and DL models