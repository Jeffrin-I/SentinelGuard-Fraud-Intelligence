# 🛡️ SentinelGuard: Real-Time Banking Fraud Intelligence & Explainable Risk Scoring

An end-to-end machine learning fraud detection platform built with **XGBoost**, **SHAP**, and **Streamlit** to score banking transactions in real time (<100ms) while providing regulatory-compliant explainability.

🔴 **Live Interactive App:** [Launch SentinelGuard on Streamlit Cloud](https://sentinelguard-fraud-intelligence.streamlit.app/)

---

## 🚀 Key Results & Benchmarks
- **Fraud Recall:** `87.0%` (Target: >80%)
- **False Positive Rate:** `0.07%` (Target: <5%)
- **ROC-AUC Score:** `0.9847`
- **PR-AUC Score:** `0.8663`

## 📊 Explainable AI (SHAP) Insights
| Global Feature Importance (Beeswarm) | Single Fraud Transaction Breakdown (Waterfall) |
| :---: | :---: |
| ![SHAP Summary](shap_summary.png) | ![SHAP Waterfall](shap_fraud_example.png) |

## 🧠 Architecture & Features
1. **Imbalanced Learning:** Native class-imbalance weighting (`scale_pos_weight`) in XGBoost trained on 284,807 credit card transactions (<0.2% fraud rate).
2. **Explainable AI (SHAP):** Global feature importance (Beeswarm) and real-time per-transaction Waterfall breakdowns explaining why each transaction was flagged or approved.
3. **Interactive Risk Simulator:** Adjustable alert threshold slider (`0.10` – `0.95`) and batch CSV scoring for compliance analysts.

## ⚙️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
