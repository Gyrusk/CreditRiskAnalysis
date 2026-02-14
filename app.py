# app.py
import streamlit as st
from src.risk_engine import RiskEvaluator
import pandas as pd

# Page config
st.set_page_config(page_title="Loan Default Risk Predictor", layout="wide")

# Custom CSS for aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .high-risk { color: #dc3545; font-weight: bold; }
    .medium-risk { color: #ffc107; font-weight: bold; }
    .low-risk { color: #28a745; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_evaluator():
    return RiskEvaluator()

try:
    evaluator = load_evaluator()
except FileNotFoundError:
    st.error("Model artifacts not found. Please run 'python train.py' first.")
    st.stop()

# Header
st.title("🛡️ Loan Default Risk Predictor")
st.markdown("### Assess your financial health and loan eligibility in seconds.")
st.markdown("---")

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.header("📝 Financial Profile")
    
    with st.form("risk_form"):
        # Income Section
        st.subheader("Income & Expenses")
        monthly_income = st.number_input("Monthly Income (₹)", min_value=1000, value=5000, step=500)
        monthly_expenses = st.number_input("Monthly Living Expenses (₹)", min_value=500, value=2000, step=100)
        
        # Debts Section
        st.subheader("Debt Obligations")
        monthly_emi = st.number_input("Current Monthly EMIs (₹)", min_value=0, value=1000, step=100)
        credit_limit = st.number_input("Total Credit Limit (₹)", min_value=1000, value=10000, step=1000)
        outstanding_balance = st.number_input("Outstanding Balance (₹)", min_value=0, value=3000, step=500)
        
        # History Section
        st.subheader("Repayment History")
        st.caption("Enter the number of months payment was delayed in the last 6 months.")
        
        d_cols = st.columns(3)
        delay_labels = ["Last Month", "2 Months Ago", "3 Months Ago", "4 Months Ago", "5 Months Ago", "6 Months Ago"]
        delays = []
        
        # Taking inputs for PAY_0 to PAY_6
        # PAY_0 is most recent
        for i, label in enumerate(delay_labels):
            with d_cols[i % 3]:
                d = st.number_input(f"{label}", min_value=0, max_value=12, value=0, key=f"delay_{i}")
                delays.append(d)
                
        submit = st.form_submit_button("Analyze Risk")

with col2:
    if submit:
        # Prepare input payload
        user_input = {
            "monthly_income": monthly_income,
            "monthly_expenses": monthly_expenses,
            "monthly_emi": monthly_emi,
            "credit_limit": credit_limit,
            "outstanding_balance": outstanding_balance,
            "delays": delays
        }
        
        # Run Inference
        result = evaluator.predict(user_input)
        
        # Display Results
        st.header("📊 Assessment Results")
        
        # Risk Badge
        risk = result['risk_category']
        prob = result['probability'] * 100
        
        color_map = {
            "Low Risk": "low-risk",
            "Medium Risk": "medium-risk",
            "High Risk": "high-risk"
        }
        color_class = color_map.get(risk, "low-risk")
        
        st.markdown(f"""
        <div class="metric-card">
            <h2 class="{color_class}">Result: {risk}</h2>
            <p>Estimated Probability of Default: <b>{prob:.1f}%</b></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### 🔍 Top Risk Factors")
        if result['risk_factors']:
            for factor, val in result['risk_factors'].items():
                st.warning(f"**{factor}**: {val}")
        else:
            st.success("No significant risk factors detected.")
            
        st.markdown("#### 💡 Recommendations")
        for rec in result['recommendations']:
            st.info(rec)
            
        # Visualizing Ratios
        st.markdown("#### 📉 Financial Ratios")
        dti = (monthly_emi / monthly_income) * 100
        util = (outstanding_balance / credit_limit) * 100
        
        r1, r2 = st.columns(2)
        r1.metric("Debt-to-Income (DTI)", f"{dti:.1f}%", delta="< 40% Ideal", delta_color="inverse")
        r2.metric("Credit Utilization", f"{util:.1f}%", delta="< 30% Ideal", delta_color="inverse")

    else:
        st.info("👈 Please enter your details on the left to generate an assessment.")
        st.markdown("""
        ### How it works?
        This system uses a **Random Forest Classifier** trained on historical credit data.
        It evaluates:
        1.  **Repayment Capacity** (DTI Ratio)
        2.  **Credit Discipline** (Utilization Ratio)
        3.  **Behavioral Trends** (Past Delays)
        
        *Disclaimer: This tool is for educational purposes only.*
        """)
