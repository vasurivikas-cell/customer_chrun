
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/customer_churn_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

# Application heading
st.title("Customer Churn Prediction")

st.write(
    "Enter customer details to predict whether the customer "
    "will leave the service or continue using it."
)

st.divider()

# Customer details
st.subheader("Enter Customer Details")

# Customer ID
customer_id = st.number_input(
    "Customer ID",
    min_value=1,
    max_value=100000,
    value=101,
    step=1
)

# Age
age = st.number_input(
    "Customer Age",
    min_value=18,
    max_value=100,
    value=30,
    step=1
)

# Tenure months
tenure_months = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=120,
    value=12,
    step=1
)

# Monthly charges
monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    max_value=10000.0,
    value=70.0,
    step=5.0
)

# Contract type
contract_type = st.selectbox(
    "Contract Type",
    ["Monthly", "One Year", "Two Year"]
)

# Internet service
internet_service = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber Optic", "No"]
)

# Support calls
support_calls = st.number_input(
    "Number of Support Calls",
    min_value=0,
    max_value=50,
    value=2,
    step=1
)

# Payment method
payment_method = st.selectbox(
    "Payment Method",
    ["Credit Card", "Bank Transfer", "Electronic Check", "Mailed Check"]
)

st.divider()

# Prediction button
if st.button(
    "Predict Customer Churn",
    type="primary"
):

    # Create input dataframe
    input_data = pd.DataFrame({

        "age": [age],

        "tenure_months": [tenure_months],

        "monthly_charges": [monthly_charges],

        "contract_type": [contract_type],

        "internet_service": [internet_service],

        "support_calls": [support_calls],

        "payment_method": [payment_method]

    })

    # Predict customer churn
    prediction = model.predict(input_data)[0]

    # Display result
    st.success("Prediction Completed Successfully!")

    st.subheader("Customer Churn Result")

    if str(prediction).strip().lower() == "yes":

        st.error("⚠️ Customer is likely to CHURN")

        st.write(
            "The customer may leave the service. "
            "Consider offering support or retention benefits."
        )

    else:

        st.success("✅ Customer is likely to STAY")

        st.write(
            "The customer is likely to continue using the service."
        )

    # Display prediction probability
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        classes = model.classes_

        churn_index = list(classes).index("Yes")

        churn_probability = probabilities[churn_index] * 100

        st.metric(
            label="Churn Probability",
            value=f"{churn_probability:.2f}%"
        )

        st.progress(float(churn_probability / 100))

    st.info(
        "This is a Machine Learning prediction, "
        "not a guaranteed customer outcome."
    )
