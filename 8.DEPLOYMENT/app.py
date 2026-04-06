import streamlit as st
import pickle
import numpy as np
import os

# -------------------------
# Load Model Safely
# -------------------------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR,
                          "..",
                          "6.FINAL_MODEL",
                          "final_productivity_model.pkl")

try:
    model = pickle.load(open(MODEL_PATH, "rb"))
    st.success("✅ Model Loaded")
except Exception as e:
    st.error(f"Model Load Error: {e}")
    st.stop()

# -------------------------
# UI
# -------------------------
st.title("👕 Garments Employee Productivity Prediction")
st.write("Enter production details to predict employee productivity.")

targeted_productivity = st.number_input(
    "Targeted Productivity", 0.0, 1.0, step=0.01)

smv = st.number_input("SMV (Standard Minute Value)", 0.0)
over_time = st.number_input("Over Time (Minutes)", 0.0)
wip = st.number_input("Work In Progress (WIP)", 0.0)
incentive = st.number_input("Incentive", 0.0)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Productivity"):

    input_data = np.array([[targeted_productivity,
                            smv,
                            over_time,
                            wip,
                            incentive]])

    prediction = model.predict(input_data)

    st.success(f"✅ Predicted Productivity: {prediction[0]:.3f}")