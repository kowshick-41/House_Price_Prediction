"""Streamlit interface for the House Price Prediction System."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "house_price_model.joblib"

st.set_page_config(page_title="House Price Prediction", page_icon="🏡", layout="centered")
st.title("🏡 House Price Prediction System")
st.write(
    "Estimate a property's median value using a Linear Regression model "
    "trained on the California Housing dataset."
)
st.caption("Educational project — predictions are estimates, not professional valuations.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        subprocess.run([sys.executable, str(ROOT / "train_model.py")], check=True)
    return joblib.load(MODEL_PATH)

try:
    bundle = load_model()
    model = bundle["model"]
    features = bundle["feature_names"]
except Exception as exc:
    st.error("The model could not be loaded. Check your internet connection and run train_model.py first.")
    st.exception(exc)
    st.stop()

st.subheader("Enter property details")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        med_inc = st.number_input("Median income (10,000 USD)", min_value=0.5, max_value=20.0, value=3.5, step=0.1)
        house_age = st.number_input("Median house age (years)", min_value=1.0, max_value=60.0, value=25.0, step=1.0)
        avg_rooms = st.number_input("Average rooms", min_value=1.0, max_value=20.0, value=5.0, step=0.1)
        avg_bedrooms = st.number_input("Average bedrooms", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    with col2:
        population = st.number_input("Block population", min_value=1.0, max_value=50000.0, value=1000.0, step=100.0)
        avg_occup = st.number_input("Average occupancy", min_value=0.5, max_value=20.0, value=3.0, step=0.1)
        latitude = st.number_input("Latitude", min_value=32.0, max_value=42.5, value=34.05, step=0.01, format="%.2f")
        longitude = st.number_input("Longitude", min_value=-125.0, max_value=-114.0, value=-118.25, step=0.01, format="%.2f")
    submitted = st.form_submit_button("Predict house price", type="primary")

if submitted:
    row = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": avg_rooms,
        "AveBedrms": avg_bedrooms,
        "Population": population,
        "AveOccup": avg_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])[features]
    prediction_100k = float(model.predict(row)[0])
    prediction_usd = prediction_100k * 100_000
    st.success(f"Estimated median house value: ${prediction_usd:,.0f} USD")
    st.info("The dataset target is expressed in units of $100,000. The displayed amount is converted to USD.")
    st.caption("Actual prices vary with market conditions and property-specific details.")
