import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="SentinelGuard | Fraud Intelligence", layout="wide")

@st.cache_resource
def load_model():
    m = xgb.XGBClassifier()
    m.load_model("sentinelguard_xgb.json")
    return m

model = load_model()

st.title("🛡️ SentinelGuard: Real-Time Banking Fraud Intelligence")
st.markdown("Explainable transaction risk scoring powered by **XGBoost** and **SHAP**.")

tab1, tab2, tab3 = st.tabs(["⚡ Single Transaction Scorer", "📂 Batch CSV Scoring", "📊 Model & SHAP Insights"])

# --- TAB 1: Real-Time Single Transaction Scorer ---
with tab1:
    st.subheader("Simulate Live Transaction Risk")
    sample_df = pd.read_csv("sample_transactions.csv")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        row_idx = st.selectbox("Load Sample Transaction Row", range(len(sample_df)))
        row_data = sample_df.iloc[[row_idx]].copy()
        
        amount = st.number_input("Transaction Amount ($)", value=float(row_data["Amount"].values[0]), min_value=0.0)
        threshold = st.slider("Alert Risk Threshold", 0.10, 0.95, 0.50, 0.05)
        row_data["Amount"] = amount
        
        score_btn = st.button("Analyze Transaction", type="primary")

    with col2:
        if score_btn:
            prob = float(model.predict_proba(row_data)[0][1])
            is_fraud = prob >= threshold
            
            m1, m2 = st.columns(2)
            m1.metric("Fraud Probability", f"{prob * 100:.2f}%")
            m2.metric("Decision", "🚨 BLOCK / REVIEW" if is_fraud else "✅ APPROVE")
            
            # Live SHAP waterfall explanation for this exact transaction
            explainer = shap.TreeExplainer(model)
            sv = explainer(row_data)
            fig, ax = plt.subplots(figsize=(8, 4))
            shap.plots.waterfall(sv[0], max_display=8, show=False)
            st.pyplot(fig)

# --- TAB 2: Batch Scoring ---
with tab2:
    st.subheader("Upload Transaction Logs (CSV)")
    uploaded = st.file_uploader("Upload CSV matching training features (or test with sample_transactions.csv)", type=["csv"])
    if uploaded:
        df_up = pd.read_csv(uploaded)
        probs = model.predict_proba(df_up)[:, 1]
        df_up["Fraud_Probability"] = np.round(probs, 4)
        df_up["Risk_Flag"] = np.where(probs >= 0.5, "HIGH RISK", "LOW RISK")
        
        c1, c2 = st.columns(2)
        c1.metric("Total Transactions Scanned", len(df_up))
        c2.metric("Flagged High-Risk Transactions", int((probs >= 0.5).sum()))
        st.dataframe(df_up.sort_values("Fraud_Probability", ascending=False), use_container_width=True)

# --- TAB 3: Global SHAP & Metrics ---
with tab3:
    st.subheader("Model Performance & Global Feature Drivers")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fraud Recall", "87.0%", "Target: >80%")
    c2.metric("ROC-AUC", "0.9847")
    c3.metric("PR-AUC", "0.8663")
    c4.metric("False Positive Rate", "0.07%", "Target: <5%")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.image("shap_summary.png", caption="Global Feature Importance (SHAP Beeswarm)")
    with col_b:
        st.image("shap_fraud_example.png", caption="Sample Fraud Case Breakdown (SHAP Waterfall)")
