import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Churn Prediction", page_icon="📊")
st.title("📊 Customer Churn Prediction")
st.write("Enter customer information to predict whether the customer will leave.")

yes_no = ["No", "Yes"]
internet_opts = ["No", "Yes", "No internet service"]

# --- Customer profile ---
st.subheader("Customer profile")
col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", yes_no)
with col2:
    partner = st.selectbox("Partner", yes_no)
    dependents = st.selectbox("Dependents", yes_no)

# --- Services ---
st.subheader("Services")
col1, col2 = st.columns(2)
with col1:
    phone = st.selectbox("Phone Service", yes_no, index=1)
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_security = st.selectbox("Online Security", internet_opts)
    online_backup = st.selectbox("Online Backup", internet_opts)
with col2:
    device_protection = st.selectbox("Device Protection", internet_opts)
    tech_support = st.selectbox("Tech Support", internet_opts)
    streaming_tv = st.selectbox("Streaming TV", internet_opts)
    streaming_movies = st.selectbox("Streaming Movies", internet_opts)

# --- Contract & billing ---
st.subheader("Contract & billing")
col1, col2 = st.columns(2)
with col1:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", yes_no, index=1)
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ])
with col2:
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0)
    total = st.number_input("Total Charges ($)", 0.0, 9000.0, float(tenure * monthly))

# --- Prediction ---
if st.button("Predict churn", type="primary"):
    payload = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()

        prob = result["churn_probability"]
        st.metric("Churn probability", f"{prob:.1%}")
        st.progress(prob)

        if result["churn"] == "Yes":
            st.error("⚠️ High risk: this customer is likely to churn.")
        else:
            st.success("✅ Low risk: this customer is likely to stay.")
    except requests.exceptions.RequestException as e:
        st.warning(f"Could not connect to API at {API_URL}. Is it running?\n\n{e}")