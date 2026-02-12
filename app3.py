import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# Load model assets
# -------------------------------
model = pickle.load(open("churn_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.set_page_config(page_title="ChurnGuard", layout="wide")

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
<style>
body {
    background-color: #f8fafc;
}
.navbar {
    background-color: #020617;
    padding: 18px;
    border-radius: 10px;
}
.navbar h2 {
    color: white;
    margin: 0;
}
.hero {
    padding: 40px;
}
.card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.05);
}
.footer {
    text-align: center;
    color: gray;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# Navbar
# -------------------------------
st.markdown("""
<div class="navbar">
    <h2>📊 ChurnGuard</h2>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# Hero Section
# -------------------------------
st.markdown("""
<div class="hero">
    <h1>Customer Churn Prediction Platform</h1>
    <p>
    AI-powered system to identify customers at risk of churn and help
    businesses take proactive retention actions.
    </p>
</div>
""", unsafe_allow_html=True)

# -------------------------------
# Input Form (Card)
# -------------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("👤 Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])
    SeniorCitizen = st.selectbox("Senior Citizen", ["Yes", "No"])

with col2:
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    PaymentMethod = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"]
    )

with col3:
    MonthlyCharges = st.number_input("Monthly Charges", 0.0, value=70.0)
    TotalCharges = st.number_input("Total Charges", 0.0, value=2000.0)
    PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])

st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------
# Services Card
# -------------------------------
st.markdown("<br><div class='card'>", unsafe_allow_html=True)
st.subheader("📡 Services Information")

c1, c2, c3 = st.columns(3)

with c1:
    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
    InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with c2:
    OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
    DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

with c3:
    TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
    StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------
# Prepare Data
# -------------------------------
data = {
    "gender": 1 if gender == "Male" else 0,
    "SeniorCitizen": 1 if SeniorCitizen == "Yes" else 0,
    "Partner": 1 if Partner == "Yes" else 0,
    "Dependents": 1 if Dependents == "Yes" else 0,
    "tenure": tenure,
    "PhoneService": 1 if PhoneService == "Yes" else 0,
    "PaperlessBilling": 1 if PaperlessBilling == "Yes" else 0,
    "MonthlyCharges": MonthlyCharges,
    "TotalCharges": TotalCharges,
    "MultipleLines": MultipleLines,
    "InternetService": InternetService,
    "OnlineSecurity": OnlineSecurity,
    "OnlineBackup": OnlineBackup,
    "DeviceProtection": DeviceProtection,
    "TechSupport": TechSupport,
    "StreamingTV": StreamingTV,
    "StreamingMovies": StreamingMovies,
    "Contract": Contract,
    "PaymentMethod": PaymentMethod,
}

df = pd.DataFrame([data])
df = pd.get_dummies(df)
df = df.reindex(columns=columns, fill_value=0)
df_scaled = scaler.transform(df)

# -------------------------------
# Prediction Section
# -------------------------------
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 Predict Churn Risk", use_container_width=True):
    pred = model.predict(df_scaled)[0]
    prob = model.predict_proba(df_scaled)[0][1]

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📈 Prediction Result")

    if pred == 1:
        st.error("High Churn Risk Customer")
    else:
        st.success("Low Churn Risk Customer")

    st.markdown(f"**Churn Probability:** {prob*100:.2f}%")
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------
# Footer
# -------------------------------
st.markdown("""
<div class="footer">
© 2026 ChurnGuard • AI-powered Customer Retention Platform
</div>
""", unsafe_allow_html=True)

