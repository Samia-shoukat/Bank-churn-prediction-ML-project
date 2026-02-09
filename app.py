import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Bank Customer Churn Prediction System",
    page_icon="🏦",
    layout="centered"
)

# -------------------- LOAD MODEL --------------------
model = joblib.load("churn_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

# -------------------- TITLE --------------------
st.markdown(
    "<h1 style='text-align: center;'>🏦 Bank Customer Churn Prediction System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>AI-based system to predict whether a customer is likely to leave the bank</p>",
    unsafe_allow_html=True
)

st.divider()

# -------------------- INPUT SECTION --------------------
st.subheader("📋 Customer Information")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.text_input("Credit Score", "0")
    age = st.slider("Age", 18, 90, 35)
    tenure = st.slider("Tenure (Years)", 0, 10, 3)
    num_products = st.slider("Number of Products", 1, 4, 1)

with col2:
    balance = st.text_input("Account Balance", "0")
    balance = float(balance)
    salary = st.number_input("Estimated Salary", 0, 300000, 50000)
    has_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
    is_active = st.selectbox("Is Active Member?", ["Yes", "No"])

st.subheader("🌍 Demographic Information")

col3, col4 = st.columns(2)

with col3:
    geography = st.selectbox("Country", ["Pakistan", "Germany", "Spain", "USA", "france"])

with col4:
    gender = st.selectbox("Gender", ["Male", "Female"])

# -------------------- DATAFRAME --------------------
input_df = pd.DataFrame([{
    "CreditScore": credit_score,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": num_products,
    "HasCrCard": 1 if has_card == "Yes" else 0,
    "IsActiveMember": 1 if is_active == "Yes" else 0,
    "EstimatedSalary": salary,
    "Geography": geography,
    "Gender": gender
}])

# -------------------- PREDICTION --------------------
st.divider()

if st.button("🔍 Predict Customer Churn"):
    input_trans = preprocessor.transform(input_df)
    prob = model.predict_proba(input_trans)[:, 1][0]

    st.subheader("📊 Prediction Result")

    st.progress(float(prob))

    if prob >= 0.7:
        st.error(f"❌ High Risk: Customer is likely to churn ({prob*100:.2f}%)")
        st.markdown("**Risk Level:** 🔴 High")
    elif prob >= 0.4:
        st.warning(f"⚠ Medium Risk: Customer may churn ({prob*100:.2f}%)")
        st.markdown("**Risk Level:** 🟠 Medium")
    else:
        st.success(f"✅ Low Risk: Customer is likely to stay ({(1-prob)*100:.2f}%)")
        st.markdown("**Risk Level:** 🟢 Low")

    st.caption("Prediction is based on machine learning model trained on historical bank customer data.")
