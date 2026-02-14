# Loan Default Risk Predictor - Execution Guide

## Project Overview
This system predicts the likelihood of loan default for consumer credit applicants. It uses a **Random Forest Classifier** trained on the *Default of Credit Card Clients* dataset.

## Setup Instructions

### 1. Prerequisites
- python 3.8+
- pip

### 2. Installation
Run the following command to install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Data Setup
Ensure `default of credit card clients.xls` is in the root directory.

### 4. Training the Model
To retrain the model (or if running for the first time):
```bash
python train.py
```
This will:
- Load and synthesize missing features (Income, EMI).
- Train the Random Forest.
- Save the model to `model/risk_model.joblib`.

### 5. Running the Application
Launch the web interface:
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.

## Usage Guide
1.  **Enter Financial Details**: Input monthly income, existing EMIs, and credit card usage on the left sidebar.
2.  **Repayment History**: Indicate if you had any payment delays in the last 6 months (0 = no delay).
3.  **Analyze**: Click "Analyze Risk".
4.  **Interpret Results**:
    -   **Risk Category**: Low, Medium, or High.
    -   **Probability**: The raw likelihood of default.
    -   **Top Factors**: The specific financial indicators driving the risk (e.g., High DTI).

## System Design Notes
-   **Missing Data Handling**: The original dataset lacked 'Income' and 'EMI'. These were synthesized using statistical assumptions based on Credit Limit and Bill Amount to demonstrate the feature engineering logic requested.
-   **Rule Overrides**: Even if the ML model predicts low risk, hard rules (e.g., DTI > 60%) will trigger warnings/high risk to ensure financial safety.
