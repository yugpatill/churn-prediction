import os

import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Churn Predictor", layout="wide")
st.title("Customer Churn Predictor")

with st.sidebar:
    st.header("API")
    try:
        h = requests.get(f"{API_URL}/health", timeout=3).json()
        if h.get("model_loaded"):
            st.success(f"Model loaded  |  ROC-AUC {h.get('roc_auc', 0):.3f}")
        else:
            st.warning("API up, model not loaded")
    except Exception as e:
        st.error(f"Cannot reach API: {e}")
    st.caption(API_URL)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)

with col2:
    st.subheader("Services")
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_bk = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

with col3:
    st.subheader("Billing")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    pay_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    monthly = st.number_input("Monthly Charges ($)", min_value=0.0, value=79.85, step=1.0)
    total = st.number_input("Total Charges ($)", min_value=0.0, value=159.70, step=10.0)

payload = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multi,
    "InternetService": internet,
    "OnlineSecurity": online_sec,
    "OnlineBackup": online_bk,
    "DeviceProtection": device,
    "TechSupport": tech,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": pay_method,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
}

st.divider()

if st.button("Predict", type="primary", use_container_width=True):
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        result = r.json()
    except Exception as e:
        st.error(f"Request failed: {e}")
        st.stop()

    prob = result["churn_probability"]
    verdict = result["prediction"]
    reasons = result["top_reasons"]

    left, right = st.columns(2)

    with left:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%"},
                title={"text": "Churn probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#d62728" if prob >= 0.5 else "#2ca02c"},
                    "steps": [
                        {"range": [0, 40], "color": "#d4edda"},
                        {"range": [40, 70], "color": "#fff3cd"},
                        {"range": [70, 100], "color": "#f8d7da"},
                    ],
                },
            )
        )
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

        if verdict == "churn":
            st.error(f"Prediction: **CHURN** ({prob:.1%})")
        else:
            st.success(f"Prediction: **STAY** ({prob:.1%})")

    with right:
        st.subheader("Top contributing features")
        if not reasons:
            st.info("No features pushed toward churn.")
        else:
            max_impact = max(r["impact"] for r in reasons)
            for i, r_item in enumerate(reasons, start=1):
                st.markdown(f"**{i}. {r_item['feature']}**  \nSHAP: `+{r_item['impact']:.3f}`")
                st.progress(min(1.0, r_item["impact"] / max_impact))
