import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and columns
model = joblib.load("car_price_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("🚗 Car Price Prediction")

# User inputs
model_year = st.number_input("Model Year", 2000, 2025, 2020)
milage = st.number_input("Milage", 0, 200000, 30000)
engine_size = st.number_input("Engine Size (L)", 0.0, 10.0, 2.0)
accident = st.selectbox("Accident History", [0, 1])

brand = st.selectbox("Brand", ["Audi", "BMW", "Bentley"])
transmission = st.selectbox("Transmission", ["Automatic", "Manual"])

if st.button("Predict"):

    # Create empty dataframe with ALL 127 columns
    input_df = pd.DataFrame(0, index=[0], columns=feature_columns)

    # Fill numeric values
    input_df["model_year"] = model_year
    input_df["milage"] = milage
    input_df["engine_size_L"] = engine_size
    input_df["accident"] = accident

    # Activate correct brand dummy
    brand_column = f"brand_{brand}"
    if brand_column in input_df.columns:
        input_df[brand_column] = 1

    # Activate correct transmission dummy
    transmission_column = f"transmission_{transmission}"
    if transmission_column in input_df.columns:
        input_df[transmission_column] = 1

    prediction = model.predict(input_df)

    st.success(f"Estimated Price: ${prediction[0]:,.2f}")
import os
import joblib

# Get the path to the directory where app.py is located
base_path = os.path.dirname(__file__)
model_path = os.path.join(base_path, "car_price_model.pkl")

model = joblib.load(model_path)