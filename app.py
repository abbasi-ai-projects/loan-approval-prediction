
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf

# Load saved model and preprocessor
model = tf.keras.models.load_model("loan_approval_model.keras")
preprocessor = joblib.load("preprocessor.pkl")

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction")
st.write("Enter applicant details to predict loan approval.")

st.info("This is an educational ANN project, not an actual lending decision.")

# Input form
with st.form("loan_form"):

    st.subheader("Applicant Information")

    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])

    applicant_income = st.number_input(
        "Applicant Income", min_value=0, value=5000
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income", min_value=0, value=0
    )

    loan_amount = st.number_input(
        "Loan Amount (in dataset units)", min_value=1, value=150
    )

    loan_term = st.number_input(
        "Loan Amount Term (months)", min_value=1, value=360
    )

    credit_history = st.selectbox(
        "Credit History", [1.0, 0.0]
    )

    property_area = st.selectbox(
        "Property Area", ["Urban", "Rural", "Semiurban"]
    )

    submit = st.form_submit_button("Predict Loan Status")

# Prediction
if submit:

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    processed_data = preprocessor.transform(input_data)

    probability = float(model.predict(processed_data, verbose=0)[0][0])

    st.subheader("Prediction Result")

    if probability >= 0.5:
        st.success("Prediction: Loan Approved")
    else:
        st.error("Prediction: Loan Rejected")

    st.write(f"Approval probability: {probability * 100:.2f}%")
