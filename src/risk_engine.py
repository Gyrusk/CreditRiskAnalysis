# src/risk_engine.py
import joblib
import pandas as pd
import numpy as np
import os

class RiskEvaluator:
    def __init__(self, model_path="model/risk_model.joblib"):
        self.model_path = model_path
        self.model = None
        self.feature_names = [
            'LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1', 
            'INCOME', 'EMI', 'DTI', 'CREDIT_UTILIZATION',
            'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'
        ]
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
        else:
            raise FileNotFoundError(f"Model not found at {self.model_path}. Please train the model first.")

    def predict(self, input_data):
        """
        input_data: dict with keys matching the feature names (or raw inputs to be transformed)
        """
        # 1. Transform basic inputs to Model Features
        processed_input = self._preprocess_input(input_data)
        
        # 2. Get Probability
        prob_default = self.model.predict_proba(processed_input)[0][1] # Probability of Class 1 (Default)
        
        # 3. Determine Risk Category (Model based)
        if prob_default < 0.30:
            risk_category = "Low Risk"
        elif prob_default < 0.70:
            risk_category = "Medium Risk"
        else:
            risk_category = "High Risk"
            
        # 4. Apply Rule-Based Overrides
        risk_category, recommendations = self._apply_rules_and_recommendations(input_data, risk_category, prob_default)
        
        # 5. Get Top Risk Factors (Simple approach: return keys with extreme values)
        factors = self._get_contributing_factors(input_data)

        return {
            "probability": round(prob_default, 2),
            "risk_category": risk_category,
            "recommendations": recommendations,
            "risk_factors": factors
        }

    def _preprocess_input(self, data):
        # Calculate derived features
        # income = data['monthly_income']
        # emi = data['monthly_emi']
        # limit = data['credit_limit']
        # bill = data['outstanding_balance']
        
        dti = data['monthly_emi'] / data['monthly_income'] if data['monthly_income'] > 0 else 1.0
        util = data['outstanding_balance'] / data['credit_limit'] if data['credit_limit'] > 0 else 0.0
        
        # Create a dataframe with the exact columns expected by the model
        # Note: mapping user inputs to the random forest features
        features = {
            'LIMIT_BAL': data['credit_limit'],
            'AGE': 30, # Default assumption if not interacting
            'BILL_AMT1': data['outstanding_balance'],
            'PAY_AMT1': 0, # Assuming no payment made yet for this month
            'INCOME': data['monthly_income'],
            'EMI': data['monthly_emi'],
            'DTI': dti,
            'CREDIT_UTILIZATION': util,
            'PAY_0': data['delays'][0],
            'PAY_2': data['delays'][1],
            'PAY_3': data['delays'][2],
            'PAY_4': data['delays'][3],
            'PAY_5': data['delays'][4],
            'PAY_6': data['delays'][5]
        }
        
        df = pd.DataFrame([features], columns=self.feature_names)
        return df

    def _apply_rules_and_recommendations(self, data, current_risk, prob):
        recs = []
        dti = data['monthly_emi'] / data['monthly_income'] if data['monthly_income'] > 0 else 1.0
        util = data['outstanding_balance'] / data['credit_limit'] if data['credit_limit'] > 0 else 0.0
        
        # Rule 1: High DTI
        if dti > 0.60:
            recs.append("Critical: Your Debt-to-Income ratio is very high. Consider restructuring EMIs.")
            if current_risk == "Low Risk":
                current_risk = "Medium Risk" # Upgrade risk even if model says low
        
        # Rule 2: High Utilization
        if util > 0.85:
            recs.append("Warning: You are using >85% of your credit limit. This negatively impacts your credit score.")
            
        # Rule 3: Recent Delinquency
        if data['delays'][0] > 0: # PAY_0 is the most recent month
            recs.append("Urgent: You have a payment delay in the most recent month. Pay immediately to avoid default.")
            current_risk = "High Risk" # Immediate High Risk if currently defaulting
            
        if not recs:
            recs.append("Great financial health! Maintain your current repayment discipline.")
            
        return current_risk, recs

    def _get_contributing_factors(self, data):
        factors = {}
        dti = data['monthly_emi'] / data['monthly_income']
        if dti > 0.4: factors['Debt-to-Income Ratio'] = f"{dti:.2f}"
        
        util = data['outstanding_balance'] / data['credit_limit']
        if util > 0.5: factors['Credit Utilization'] = f"{util:.2f}"
        
        if sum(data['delays']) > 0:
            factors['Payment Delays'] = f"{sum(data['delays'])} months delayed"
            
        return factors
