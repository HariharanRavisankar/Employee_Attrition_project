import streamlit as st
import pandas as pd
import joblib

# Load model & columns
model = joblib.load("attrition_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("Employee Attrition Prediction")

# --- Inputs ---
age = st.slider("Age", 18, 60, 30)
monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])
overtime = st.selectbox("OverTime", ["Yes", "No"])
years_at_company = st.slider("Years At Company", 0, 40, 5)
business_travel = st.selectbox("Business Travel",
                               ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])


if st.button("Predict"):

    # Define categorical columns (same as training)
    categorical_cols = [
        "BusinessTravel",
        "Department",
        "EducationField",
        "Gender",
        "JobRole",
        "MaritalStatus",
        "OverTime"
    ]

    # Everything else is numerical
    numerical_cols = [col for col in feature_columns if col not in categorical_cols]

    # Fill numerical with 0
    input_dict = {col: 0 for col in numerical_cols}

    # Fill categorical with a valid default value
    input_dict.update({
        "BusinessTravel": business_travel,
        "Department": "Sales",
        "EducationField": "Life Sciences",
        "Gender": "Male",
        "JobRole": "Sales Executive",
        "MaritalStatus": "Single",
        "OverTime": overtime
    })

    # Update real numeric inputs
    input_dict.update({
        "Age": age,
        "MonthlyIncome": monthly_income,
        "JobSatisfaction": job_satisfaction,
        "YearsAtCompany": years_at_company
    })

    input_df = pd.DataFrame([input_dict])

    # Ensure correct column order
    input_df = input_df[feature_columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠ High Risk (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Low Risk (Probability: {probability:.2f})")