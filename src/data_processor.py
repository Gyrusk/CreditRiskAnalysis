# src/data_processor.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.scaler = StandardScaler()
        self.feature_columns = [
            'LIMIT_BAL', 'AGE', 'BILL_AMT1', 'PAY_AMT1', 
            'INCOME', 'EMI', 'DTI', 'CREDIT_UTILIZATION',
            'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'
        ]

    def load_data(self):
        """Loads data from Excel file (skipping the first header row)"""
        try:
            # The dataset usually has two header rows. The second one (index 1) has the actual names.
            df = pd.read_excel(self.file_path, header=1)
            return df
        except Exception as e:
            raise Exception(f"Error loading data: {e}")

    def enrich_data(self, df):
        """
        Synthesizes 'INCOME' and 'EMI' columns because they are missing in the original dataset.
        Assumption: 
        - Income is roughly 1/3rd of the Credit Limit (conservative estimate for credit cards).
        - EMI is a random fraction of the first month's bill (simulating existing obligations).
        """
        np.random.seed(42)  # For reproducibility
        
        # Synthesize INCOME: Normal distribution around Limit/3
        df['INCOME'] = df['LIMIT_BAL'].apply(lambda x: max(x / 3, 20000))  # Minimum income floor
        
        # Add some noise to income to make it realistic
        noise = np.random.normal(0, 5000, len(df))
        df['INCOME'] = df['INCOME'] + noise
        df['INCOME'] = df['INCOME'].apply(lambda x: max(x, 5000)) # Ensure no negative income

        # Synthesize EMI: Assume EMI is roughly 5-20% of current bill amount or a base value
        # Using BILL_AMT1 as proxy for current debt load
        df['EMI'] = df['BILL_AMT1'].apply(lambda x: max(x * 0.1, 0)) 
        
        # Add random other EMIs (car, home)
        other_emi = np.random.uniform(0, 5000, len(df))
        df['EMI'] = df['EMI'] + other_emi
        
        return df

    def feature_engineering(self, df):
        """Creates interpretable financial features."""
        # Clean payment status: -1 and -2 usually mean 'pay duly' or 'no consumption', map to 0 for risk
        pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
        for col in pay_cols:
            df[col] = df[col].apply(lambda x: max(x, 0)) # Map negatives to 0 (no delay)

        # 1. Debt-to-Income Ratio (DTI)
        # Using a fixed 'living expense' assumption if not available (e.g., 30% of income)
        # DTI = (EMI + Estimated Living Expenses) / Income
        # Here we just use EMI / Income for the ratio feature to be specific to debt load
        df['DTI'] = df['EMI'] / df['INCOME']
        
        # 2. Credit Utilization Ratio
        df['CREDIT_UTILIZATION'] = df['BILL_AMT1'] / df['LIMIT_BAL']
        
        # Handle division by zero or infinites
        df.replace([np.inf, -np.inf], 0, inplace=True)
        df.fillna(0, inplace=True)
        
        return df

    def preprocess_for_training(self, df):
        """Prepares X and y for training."""
        df = self.enrich_data(df)
        df = self.feature_engineering(df)
        
        # Target: default payment next month
        y = df['default payment next month']
        X = df[self.feature_columns]
        
        return X, y

    def get_feature_names(self):
        return self.feature_columns
