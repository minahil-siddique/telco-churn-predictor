"""Streamlit app: churn risk for one customer or a whole customer list."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from churn.data import INPUT_COLUMNS, add_features, clean_inputs
from churn.model import explain_customers, readable

ROOT = Path(__file__).parent
FIGS = ROOT / "reports" / "figures"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


@st.cache_resource
def load_model():
    pipe = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    return pipe, meta


pipe, meta = load_model()
THRESHOLD = meta["threshold"]
OPTS = meta["options"]

# What a retention team could do about each driver.
ACTIONS = {
    "Contract: Month-to-month": "Offer a discount for moving to a 1- or 2-year contract.",
    "PaymentMethod: Electronic check": "Encourage automatic payment (card or bank transfer).",
    "InternetService: Fiber optic": "Check fiber service quality and price against competitors.",
    "OnlineSecurity: No": "Offer a free trial of online security.",
    "TechSupport: No": "Offer a free tech support check-in.",
    "tenure": "New customer: add an onboarding call in the first 3 months.",
    "PaperlessBilling: Yes": "Send a clear monthly bill summary so charges never surprise them.",
    "MonthlyCharges": "Review their plan: they may be paying for services they don't use.",
}


def risk_label(p):
    if p >= THRESHOLD:
        return "High risk", "🔴"
    if p >= THRESHOLD * 0.6:
        return "Watch", "🟠"
    return "Low risk", "🟢"


def reasons(customer: pd.DataFrame, n=5):
    contrib = explain_customers(pipe, customer)
    if contrib is None:
        return []
    row = contrib.iloc[0].sort_values(key=abs, ascending=False).head(n)
    return [(readable(name), value) for name, value in row.items() if abs(value) > 0.01]


def describe(name: str, customer: pd.DataFrame) -> str:
    """Show the customer's own value for numeric drivers, e.g. 'tenure (5 months)'."""
    units = {"tenure": " months", "MonthlyCharges": "$", "TotalCharges": "$", "NumServices": " services"}
    if name not in units:
        return name
    v = add_features(customer)[name].iloc[0]
    return f"{name} (${v:,.0f})" if units[name] == "$" else f"{name} ({v:,.0f}{units[name]})"


st.title("📉 Customer Churn Predictor")
st.caption(
    f"Predicts which telecom customers are likely to cancel, and why. "
    f"Model: {meta['model']}, trained on {meta['rows']:,} customers. "
    f"On held-out data it finds {meta['test_metrics']['recall']:.0%} of customers who left "
    f"(ROC-AUC {meta['test_metrics']['roc_auc']:.2f})."
)

single, batch, about = st.tabs(["One customer", "Score a customer list", "How the model works"])

with single:
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, 5)
            contract = st.selectbox("Contract", OPTS["Contract"])
            payment = st.selectbox("Payment method", OPTS["PaymentMethod"])
            paperless = st.selectbox("Paperless billing", OPTS["PaperlessBilling"])
            monthly = st.number_input("Monthly charges ($)", 0.0, 200.0, 85.0, step=5.0)
            total = st.number_input("Total charges ($)", 0.0, 10000.0, float(tenure * 85.0), step=50.0)
        with c2:
            st.subheader("Services")
            phone = st.selectbox("Phone service", OPTS["PhoneService"], index=1)
            multiple = st.selectbox("Multiple lines", OPTS["MultipleLines"])
            internet = st.selectbox("Internet service", OPTS["InternetService"], index=1)
            security = st.selectbox("Online security", OPTS["OnlineSecurity"])
            backup = st.selectbox("Online backup", OPTS["OnlineBackup"])
        with c3:
            st.subheader("Extras and profile")
            protection = st.selectbox("Device protection", OPTS["DeviceProtection"])
            tech = st.selectbox("Tech support", OPTS["TechSupport"])
            tv = st.selectbox("Streaming TV", OPTS["StreamingTV"])
            movies = st.selectbox("Streaming movies", OPTS["StreamingMovies"])
            gender = st.selectbox("Gender", OPTS["gender"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", OPTS["Partner"])
            dependents = st.selectbox("Dependents", OPTS["Dependents"])
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "SeniorCitizen": int(senior == "Yes"), "tenure": tenure, "MonthlyCharges": monthly,
            "TotalCharges": total, "gender": gender, "Partner": partner, "Dependents": dependents,
            "PhoneService": phone, "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": protection,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
        }])[INPUT_COLUMNS]
        p = float(pipe.predict_proba(customer)[0, 1])
        label, icon = risk_label(p)

        left, right = st.columns([1, 2])
        left.metric("Churn probability", f"{p:.0%}")
        left.markdown(f"### {icon} {label}")
        left.caption(f"High risk means at or above {THRESHOLD:.0%}, the cut-off that balanced "
                     "catching churners against false alarms in testing.")
        why = reasons(customer)
        with right:
            st.markdown("**Why the model thinks so**")
            for name, value in why:
                arrow = "⬆️ raises" if value > 0 else "⬇️ lowers"
                st.write(f"{arrow} risk: **{describe(name, customer)}**")
            keys = [name if name in ACTIONS else name.split(":")[0] for name, value in why if value > 0]
            todo = [ACTIONS[k] for k in keys if k in ACTIONS]
            if todo and p >= THRESHOLD * 0.6:
                st.markdown("**Suggested retention actions**")
                for action in dict.fromkeys(todo):
                    st.write(f"- {action}")

with batch:
    st.write("Upload a CSV of customers and get them back ranked by churn risk, "
             "so a retention team knows who to call first.")
    sample = ROOT / "data" / "sample_customers.csv"
    if sample.exists():
        st.download_button("Download a sample CSV", sample.read_bytes(), "sample_customers.csv", "text/csv")
    upload = st.file_uploader("Customer CSV (same columns as the sample)", type="csv")
    if upload is not None:
        df = pd.read_csv(upload)
        missing = [c for c in INPUT_COLUMNS if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            X = clean_inputs(df[INPUT_COLUMNS])
            out = df.copy()
            out["churn_probability"] = pipe.predict_proba(X)[:, 1].round(3)
            out["risk"] = [risk_label(p)[0] for p in out["churn_probability"]]
            out = out.sort_values("churn_probability", ascending=False)
            high = (out["risk"] == "High risk").sum()
            st.success(f"{len(out):,} customers scored: {high:,} high risk "
                       f"({high / len(out):.0%}).")
            first = [c for c in ("customerID", "churn_probability", "risk", "Contract", "tenure", "MonthlyCharges") if c in out]
            st.dataframe(out[first + [c for c in out.columns if c not in first]], width="stretch", hide_index=True)
            st.download_button("Download ranked list", out.to_csv(index=False).encode(), "churn_scores.csv", "text/csv")

with about:
    st.markdown("Built on the IBM Telco Customer Churn dataset (7,043 customers). "
                "Five models were compared with 5-fold cross-validation, plus a neural network, "
                "and the best was tuned with Grid Search. Full write-up in the GitHub README.")
    figs = [("09_shap_summary.png", "What drives churn"), ("07_roc_curves.png", "Model comparison"),
            ("02_churn_by_contract.png", "Churn by contract"), ("03_tenure_by_churn.png", "Churn by tenure")]
    cols = st.columns(2)
    for i, (name, caption) in enumerate(figs):
        if (FIGS / name).exists():
            cols[i % 2].image(str(FIGS / name), caption=caption, width="stretch")
