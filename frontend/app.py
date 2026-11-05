
import streamlit as st
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("⚙️ Predictive Maintenance")

st.sidebar.caption("AI-powered engine health monitoring")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Engine Prediction", "Prediction History"]
)
if page == "Dashboard":

    st.title("⚙️ Intelligent Predictive Maintenance")
    st.caption("AI-powered engine health monitoring and failure prediction")

    try:
        response = requests.get(f"{API_URL}/health", timeout=5)

        if response.status_code == 200:
            st.success("Backend Status: Connected")
        else:
            st.error("Backend Status: Disconnected")

    except requests.exceptions.RequestException as e:
        st.error(f"Backend connection error: {e}")



    # Live prediction summary
    try:
        history_response = requests.get(
            f"{API_URL}/history",
            timeout=5
        )

        if history_response.status_code == 200:
            history = history_response.json()

            total_predictions = len(history)

            rf_failures = sum(
                item["rf_status"] == "Failure Soon"
                for item in history
            )

            ann_failures = sum(
                item["ann_status"] == "Failure Soon"
                for item in history
            )

            st.subheader("Live Prediction Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Predictions",
                total_predictions
            )

            col2.metric(
                "RF Failure Predictions",
                rf_failures
            )

            col3.metric(
                "ANN Failure Predictions",
                ann_failures
            )

    except requests.exceptions.RequestException:
        st.warning("Unable to load prediction summary.")

    st.divider()

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("RF Classifier Accuracy", "94%")
    col2.metric("ANN Classifier Accuracy", "94%")
    col3.metric("RF Regressor MAE", "12.22")
    col4.metric("ANN Regressor MAE", "11.94")

    st.divider()

    st.subheader("About the System")

    st.write(
        """
        This system uses Machine Learning and Deep Learning models
        to estimate the Remaining Useful Life (RUL) of aircraft engines
        and predict potential failure risk.
        """
    )

    st.info(
        "Dataset: NASA C-MAPSS FD001 | "
        "Models: Random Forest and Artificial Neural Network"
    )

    st.caption(
        "Performance values are from the held-out test evaluation, "
        "not live predictions."
    )


elif page == "Engine Prediction":

    st.title("🔍 Engine Health Prediction")

    st.caption(
        "Predict remaining useful life and failure risk "
        "using Random Forest and ANN models."
    )

    st.info(
        "Enter the latest engine cycle, operating settings, "
        "and sensor readings to generate a prediction."
    )
    with st.form("prediction_form"):

        st.subheader("Engine Information")

        col1, col2 = st.columns(2)

        with col1:
            engine_id = st.number_input(
                "Engine ID", min_value=1, value=1
            )

        with col2:
            cycle = st.number_input(
                "Cycle", min_value=1.0, value=150.0
            )

        st.divider()
        st.subheader("Operating Settings")

        col1, col2, col3 = st.columns(3)

        with col1:
            setting_1 = st.number_input("Setting 1", value=0.002, format="%.6f")

        with col2:
            setting_2 = st.number_input("Setting 2", value=0.0003, format="%.6f")

        with col3:
            setting_3 = st.number_input("Setting 3", value=100.0)

        st.divider()
        st.subheader("Engine Sensor Readings")

        sensor_defaults = {
            "sensor_2": 642.5,
            "sensor_3": 1590.2,
            "sensor_4": 1400.0,
            "sensor_6": 21.6,
            "sensor_7": 553.0,
            "sensor_8": 2388.0,
            "sensor_9": 9060.0,
            "sensor_11": 47.0,
            "sensor_12": 521.0,
            "sensor_13": 2388.0,
            "sensor_14": 8130.0,
            "sensor_15": 8.4,
            "sensor_17": 392.0,
            "sensor_20": 39.0,
            "sensor_21": 23.4
        }

        sensor_names = list(sensor_defaults.keys())

        sensor_cols = st.columns(3)

        sensor_values = {}

        for index, sensor in enumerate(sensor_names):
            with sensor_cols[index % 3]:
                sensor_values[sensor] = st.number_input(
                    sensor,
                    value=sensor_defaults[sensor],
                    key=sensor
                )

        submitted = st.form_submit_button(
            "Predict Engine Health",
            use_container_width=True
        )

    if submitted:

        payload = {
            "engine_id": engine_id,
            "cycle": cycle,
            "setting_1": setting_1,
            "setting_2": setting_2,
            "setting_3": setting_3,
            **sensor_values
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=60
            )

            if response.status_code == 200:

                result = response.json()
                predictions = result["predictions"]
                status = result["maintenance_status"]

                st.success("Prediction completed successfully!")

                st.divider()
                st.subheader("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("### Random Forest")
                    st.metric(
                        "Remaining Useful Life",
                        f'{predictions["Random_Forest_RUL"]} cycles'
                    )
                    st.metric(
                        "Failure Probability",
                        f'{predictions["Random_Forest_Failure_Probability"] * 100:.2f}%'
                    )
                    st.write("Maintenance Status:", status["Random_Forest"])

                with col2:
                    st.markdown("### Artificial Neural Network")
                    st.metric(
                        "Remaining Useful Life",
                        f'{predictions["ANN_RUL"]} cycles'
                    )
                    st.metric(
                        "Failure Probability",
                        f'{predictions["ANN_Failure_Probability"] * 100:.2f}%'
                    )
                    st.write("Maintenance Status:", status["ANN"])

                st.warning(
                    "Failure probabilities are model outputs and have not "
                    "been calibrated. Use them as indicative risk scores, "
                    "not precise real-world probabilities."
                )

            else:
                st.error(f"Prediction failed: {response.text}")

        except requests.exceptions.RequestException as e:
            st.error(f"API connection error: {e}")


elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.caption(
        "View previously generated engine health predictions."
    )

    st.info(
        "All records displayed here are retrieved "
        "from the SQLite database."
    )
    if st.button("Refresh History"):
        st.rerun()

    try:
        response = requests.get(
            f"{API_URL}/history",
            timeout=10
        )

        if response.status_code == 200:

            history = response.json()

            if history:

                df = pd.DataFrame(history)

                st.metric("Total Predictions", len(df))

                st.subheader("Saved Prediction Records")

                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No prediction history found.")

        else:
            st.error(f"Unable to load history: {response.status_code}")

    except requests.exceptions.RequestException as e:
        st.error(f"API connection error: {e}")
