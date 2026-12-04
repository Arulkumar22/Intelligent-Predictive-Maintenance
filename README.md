# Intelligent Predictive Maintenance System

An AI-based predictive maintenance application that estimates the Remaining Useful Life (RUL) of aircraft engines and identifies potential failure risk using Machine Learning and Deep Learning models.

## Project Overview

This project uses the NASA C-MAPSS FD001 dataset to predict engine degradation and support proactive maintenance decisions.

The application includes:

- Exploratory Data Analysis and sensor analysis
- Data preprocessing and feature engineering
- Remaining Useful Life (RUL) calculation
- Failure-soon classification
- Random Forest and Artificial Neural Network models
- FastAPI prediction service
- SQLite prediction history storage
- Streamlit interactive dashboard

## Models Used

| Model | Task |
|---|---|
| Random Forest Regressor | Estimate RUL |
| Random Forest Classifier | Predict failure risk |
| ANN Regressor | Estimate RUL |
| ANN Classifier | Predict failure risk |

## Model Evaluation

The following metrics were obtained on the validation dataset.

### RUL Regression

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | 10.89 | 16.01 | 0.8526 |
| ANN | 11.42 | 15.45 | 0.8628 |

### Failure Classification

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Random Forest | 95.72% | 81.95% | 92.26% | 86.80% |
| ANN | 96.44% | 89.92% | 86.29% | 88.07% |

The Random Forest classifier achieved higher recall, while the ANN classifier achieved higher precision, accuracy, and F1-score.

## API Features

The FastAPI application provides:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome information |
| POST | `/predict` | Predict RUL and failure risk |
| GET | `/history` | Retrieve saved prediction history |

The `/predict` endpoint accepts one engine sensor reading containing 19 input features. It returns predictions from both Random Forest and ANN models and saves the prediction results in SQLite.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- FastAPI
- SQLite
- Matplotlib and Seaborn
- Streamlit
- Requests
- Jupyter Notebook

## Project Structure

```text
Intelligent-Predictive-Maintenance/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── random_forest_classifier.pkl
│   ├── random_forest_regressor.pkl
│   ├── ann_classifier.keras
│   ├── ann_regressor.keras
│   └── scaler.pkl
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── frontend/
│   └── app.py
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Arulkumar22/Intelligent-Predictive-Maintenance.git
cd Intelligent-Predictive-Maintenance
```

### 2. Create a Conda environment

```bash
conda create -n resume_project python=3.11 -y
conda activate resume_project
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the NASA C-MAPSS dataset and place these FD001 files inside `data/raw/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

The raw dataset is excluded from this Git repository.

### 5. Start the FastAPI backend

```bash
uvicorn main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Start the Streamlit dashboard

Open a second terminal, activate the same Conda environment, navigate to the project directory, and run:

```bash
streamlit run frontend/app.py
```

## Dataset

NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset — FD001.

Dataset source: [NASA Prognostics Center of Excellence](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

## Important Notes

- The project uses 19 engine operating and sensor features.
- Six constant or near-constant sensors were removed during preprocessing.
- RUL values are capped at 125 cycles.
- Failure Soon is defined as RUL less than or equal to 30 cycles.
- The ANN failure score is an uncalibrated model output, not a calibrated probability.
- Predictions are based on a single supplied sensor reading, not a complete engine time-series history.
- Model evaluation figures above are validation results, not test-set results.

## Future Improvements

- Support complete engine-history input.
- Calibrate failure scores.
- Add Docker deployment.
- Deploy the API to a cloud platform.
- Integrate real-time sensor data.

## Technology Description

- **Streamlit:** Frontend dashboard
- **FastAPI:** Backend prediction API
- **SQLite:** Prediction history storage
- **Scikit-learn:** Random Forest models and preprocessing
- **TensorFlow / Keras:** ANN models