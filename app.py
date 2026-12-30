
import streamlit as st
import pandas as pd
from pathlib import Path
import joblib
# Page configuration
st.set_page_config(
    page_title="ClimCasting",
    page_icon="🌦️",
    layout="wide"
)

# Application heading
st.title("🌦️ ClimCasting")
st.subheader("Tomorrow's Weather Prediction")

st.write(
    "Enter current weather conditions to predict "
    "whether rainfall is expected tomorrow."
)

st.divider()

# Weather input section
st.header("Weather Conditions")

# First row
col1, col2, col3 = st.columns(3)

with col1:
    temperature_mean = st.number_input(
        "Mean Temperature (°C)",
        min_value=-30.0,
        max_value=50.0,
        value=20.0
    )

with col2:
    temperature_max = st.number_input(
        "Maximum Temperature (°C)",
        min_value=-30.0,
        max_value=55.0,
        value=25.0
    )

with col3:
    humidity_mean = st.number_input(
        "Mean Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

# Second row
col4, col5, col6 = st.columns(3)

with col4:
    pressure_mean = st.number_input(
        "Mean Pressure (hPa)",
        min_value=800.0,
        max_value=1100.0,
        value=1012.0
    )

with col5:
    wind_speed_max = st.number_input(
        "Maximum Wind Speed",
        min_value=0.0,
        max_value=200.0,
        value=12.0
    )

with col6:
    cloud_cover_mean = st.number_input(
        "Mean Cloud Cover (%)",
        min_value=0.0,
        max_value=100.0,
        value=45.0
    )

st.divider()

# Prepare user input for the ML model
input_data = pd.DataFrame({
    "temperature_2m_mean": [temperature_mean],
    "temperature_2m_max": [temperature_max],
    "relative_humidity_2m_mean": [humidity_mean],
    "pressure_msl_mean": [pressure_mean],
    "wind_speed_10m_max": [wind_speed_max],
    "cloud_cover_mean": [cloud_cover_mean]
})


# Loading model
@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).resolve().parent
        / "artifacts"
        / "weather_model.joblib"
    )
    return joblib.load(model_path)
model = load_model()

# Displaying the result
if st.button("prdeict rainfall"):
    prob = model.predict_proba(input_data)
    pred = model.predict(input_data)

    no_rain_probability = prob[0][0]*100
    rain_probability = prob[0][1]*100

    if pred[0] == 1:
        st.success("Rain is expected tommorow")
    else:
        st.info("No rainfall is expected tommorow")

    col1,col2 = st.columns(2)
    with col1:
        st.metric(
            "Rain Probability",
            f"{rain_probability:.2f}%"
        )
    with col2:
        st.metric(
            "No Rain Probability",
            f"{no_rain_probability:.2f}%"
        )
