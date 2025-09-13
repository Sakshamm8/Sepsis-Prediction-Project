# app.py
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import pickle

# Load model + feature list
with open("xgb_model.pkl", "rb") as f:
    xgb_clf, feature_list = pickle.load(f)

# Create default input dict for all features
user_input = {feat: 0.0 for feat in feature_list}

# Replace with actual values for key vitals
user_input["HR"] = st.number_input("Heart Rate", value=80.0)
user_input["Temp"] = st.number_input("Temperature (°C)", value=37.0)
user_input["WBC"] = st.number_input("WBC count", value=5.0)
user_input["ICULOS"] = st.number_input("ICU Hours", value=1.0)
user_input["Lactate"] = st.number_input("Lactate", value=1.0)
# (others can stay at 0.0)

# Convert to DataFrame with correct column order
input_df = pd.DataFrame([user_input])[feature_list]

# Predict
prob = xgb_clf.predict_proba(input_df)[:,1][0]
st.write(f"Predicted probability of sepsis: {prob:.2f}")

# -----------------------------
# 3️⃣ Prediction
# -----------------------------
prob = xgb_clf.predict_proba(input_df)[:,1][0]
st.write(f"Predicted probability of sepsis: {prob:.2f}")

# -----------------------------
# 4️⃣ SHAP Explanation
# -----------------------------
explainer = shap.TreeExplainer(xgb_clf)
shap_values = explainer.shap_values(input_df)

st.write("Feature contributions to prediction:")
shap.initjs()
shap.force_plot(explainer.expected_value, shap_values[0,:], input_df)