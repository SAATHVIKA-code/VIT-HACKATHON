import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="UPI Sentinel | Fraud Command Center", layout="wide")

st.title("🛡️ UPI Sentinel — Real-Time Fraud & Mule Ring Monitor")
st.caption("Behavioural Profiling • Adaptive Thresholds • NetworkX Mule Detection • XGBoost + SHAP")

# Load final output from Step 6
df = pd.read_csv("final_scored_alerts.csv")

# Top KPI Cards
col1, col2, col3, col4 = st.columns(4)
high_risk = df[df['risk_score'] >= 70]
mules = df[df['is_mule_collector'] == 1]

col1.metric("Total Transactions Scanned", len(df))
col2.metric("High-Risk Alerts (≥70%)", len(high_risk))
col3.metric("Total Exposure At Risk", f"₹{high_risk['amount'].sum():,.0f}")
col4.metric("Mule-Linked Transfers", len(mules))

st.divider()

# Left: Priority Alert Queue | Right: Risk vs Amount Chart
left, right = st.columns([1.4, 1])

with left:
    st.subheader("🚨 Priority Investigation Queue (Sorted by Risk × Amount)")
    display_cols = ['transaction_id', 'sender_id', 'receiver_id', 'amount', 'risk_score', 'priority_exposure', 'shap_reason']
    st.dataframe(df[display_cols], use_container_width=True, height=350)

with right:
    st.subheader("📊 Risk Score vs. Transaction Amount")
    fig = px.scatter(
        df,
        x="amount",
        y="risk_score",
        size="priority_exposure",
        color="is_mule_collector",
        hover_data=["transaction_id", "sender_id", "receiver_id", "shap_reason"],
        labels={"is_mule_collector": "Mule Flag", "amount": "Amount (₹)", "risk_score": "Risk Score (%)"}
    )
    st.plotly_chart(fig, use_container_width=True)

# Live Transaction Inspector for Judges Demo
st.divider()
st.subheader("🔍 Single Transaction X-Ray (SHAP Explainability)")
selected_tx = st.selectbox("Select Transaction ID to Inspect:", df['transaction_id'].tolist())
row = df[df['transaction_id'] == selected_tx].iloc[0]

c1, c2, c3 = st.columns(3)
c1.info(f"**Route:** `{row['sender_id']}` ➡️ `{row['receiver_id']}`")
c2.warning(f"**Risk Score:** {row['risk_score']}% | **Exposure:** ₹{row['priority_exposure']:,.2f}")
c3.success(f"**AI Explanation:** {row['shap_reason']}")