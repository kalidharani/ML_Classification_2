import streamlit as st
import numpy as np
import joblib

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Dry Bean Classification",
    page_icon="🫘",
    layout="centered"
)

st.title("🫘 Dry Bean Classification App")
st.write("This app uses a trained Logistic Regression model to classify Dry Bean types.")

# -------------------------------
# Load Trained Model
# -------------------------------
model = joblib.load("logistic_regression_model.pkl")

# -------------------------------
# User Inputs (REAL FEATURE NAMES)
# -------------------------------
st.subheader("Enter Bean Measurements")

area = st.number_input("Area", min_value=0.0, value=5000.0)
perimeter = st.number_input("Perimeter", min_value=0.0, value=300.0)
major_axis_length = st.number_input("Major Axis Length", min_value=0.0, value=120.0)
minor_axis_length = st.number_input("Minor Axis Length", min_value=0.0, value=60.0)

# Arrange inputs in SAME ORDER as training
input_data = np.array([[area, perimeter, major_axis_length, minor_axis_length]])

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"✅ Predicted Bean Class: {prediction[0]}")
