import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("xgb_model.pkl")

# Page config
st.set_page_config(page_title="Diabetes Prediction App by Satyam", page_icon="🩺")

# Title + subtitle
st.title("🩺 Diabetes Prediction App")
st.markdown("<h4 style='text-align:center;'>by Satyam</h4>", unsafe_allow_html=True)

st.write("Enter the patient's details below to predict the outcome:")

# Input fields for all 8 features
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
blood_pressure = st.number_input("Blood Pressure", min_value=0.0, value=70.0)
skin_thickness = st.number_input("Skin Thickness", min_value=0.0, value=20.0)
insulin = st.number_input("Insulin", min_value=0.0, value=79.0)
bmi = st.number_input("BMI", min_value=0.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=33)

# Collect all inputs into array
input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                        insulin, bmi, dpf, age]])

if st.button("🔮 Predict"):
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.error("The model predicts: *Diabetic*")
    else:
        st.success("The model predicts: *Not Diabetic*")