import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Intelligent Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Intelligent Predictive Maintenance")
st.write("Predict engine Remaining Useful Life and failure risk.")

API_URL = "http://127.0.0.1:8000"

st.success("Connected to the Predictive Maintenance Dashboard")



st.header("Engine Sensor Input")

with st.form("prediction_form"):

    cycle = st.number_input("Cycle", min_value=1.0, value=100.0)

    setting_1 = st.number_input("Setting 1", value=0.002)
    setting_2 = st.number_input("Setting 2", value=0.0002)
    setting_3 = st.number_input("Setting 3", value=100.0)

    sensor_2 = st.number_input("Sensor 2", value=642.0)
    sensor_3 = st.number_input("Sensor 3", value=1580.0)
    sensor_4 = st.number_input("Sensor 4", value=1400.0)
    sensor_6 = st.number_input("Sensor 6", value=21.61)
    sensor_7 = st.number_input("Sensor 7", value=553.0)
    sensor_8 = st.number_input("Sensor 8", value=2388.0)
    sensor_9 = st.number_input("Sensor 9", value=9050.0)
    sensor_11 = st.number_input("Sensor 11", value=47.5)
    sensor_12 = st.number_input("Sensor 12", value=521.0)
    sensor_13 = st.number_input("Sensor 13", value=2388.0)
    sensor_14 = st.number_input("Sensor 14", value=8130.0)
    sensor_15 = st.number_input("Sensor 15", value=8.4)
    sensor_17 = st.number_input("Sensor 17", value=392.0)
    sensor_20 = st.number_input("Sensor 20", value=39.0)
    sensor_21 = st.number_input("Sensor 21", value=23.4)

    submitted = st.form_submit_button("Predict RUL")

if submitted:

    input_data = {
        "cycle": cycle,
        "setting_1": setting_1,
        "setting_2": setting_2,
        "setting_3": setting_3,
        "sensor_2": sensor_2,
        "sensor_3": sensor_3,
        "sensor_4": sensor_4,
        "sensor_6": sensor_6,
        "sensor_7": sensor_7,
        "sensor_8": sensor_8,
        "sensor_9": sensor_9,
        "sensor_11": sensor_11,
        "sensor_12": sensor_12,
        "sensor_13": sensor_13,
        "sensor_14": sensor_14,
        "sensor_15": sensor_15,
        "sensor_17": sensor_17,
        "sensor_20": sensor_20,
        "sensor_21": sensor_21
    }

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=input_data
        )

        if response.status_code == 200:
            result = response.json()
            st.success("Prediction completed successfully!")


            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.write("### Random Forest")
                st.metric(
                    "Predicted RUL",
                    f"{result['random_forest']['predicted_rul']} cycles"
                )
                st.write(
                    "Failure Soon:",
                    "Yes" if result["random_forest"]["failure_soon"] == 1 else "No"
                )

            with col2:
                st.write("### ANN")
                st.metric(
                    "Predicted RUL",
                    f"{result['ann']['predicted_rul']} cycles"
                )
                st.write(
                    "Failure Soon:",
                    "Yes" if result["ann"]["failure_soon"] == 1 else "No"
                )

        else:
            st.error(f"API Error: {response.text}")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Please check the backend server.")


st.divider()

st.header("Prediction History")

try:
    history_response = requests.get(
        f"{API_URL}/history"
    )

    if history_response.status_code == 200:

        history_data = history_response.json()
        if history_data:

            latest = history_data[0]

            st.subheader("Dashboard Overview")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Predictions",
                    len(history_data)
                )

            with col2:
                st.metric(
                    "Latest RF RUL",
                    f"{latest['predicted_rul_rf']:.2f} cycles"
                )

            with col3:
                st.metric(
                    "Latest ANN RUL",
                    f"{latest['predicted_rul_ann']:.2f} cycles"
                )
            st.subheader("Model Prediction Comparison")

            chart_data = {
                "Model": ["Random Forest", "ANN"],
                "Predicted RUL": [
                    latest["predicted_rul_rf"],
                    latest["predicted_rul_ann"]
                ]
            }

            chart_df = pd.DataFrame(chart_data)

            st.bar_chart(
                chart_df,
                x="Model",
                y="Predicted RUL"
            )

        if history_data:
            st.dataframe(
                history_data,
                use_container_width=True
            )

            st.write(
                f"Total Predictions: {len(history_data)}"
            )

        else:
            st.info("No prediction history available.")

    else:
        st.error("Unable to retrieve prediction history.")

except requests.exceptions.ConnectionError:
    st.error("Cannot connect to the FastAPI backend.")