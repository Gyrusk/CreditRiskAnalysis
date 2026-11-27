<div align="center">

# 🛡️ Loan Default Risk Predictor

### Know your credit risk before the bank does.

A Streamlit app that estimates the probability of loan default with a **Random Forest** trained on the *Default of Credit Card Clients* dataset. It explains the drivers behind each score and backs the model with hard financial-safety rules.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

</div>

---

## ✨ What you get

- **Risk category:** Low, Medium or High, with the raw default probability
- **Top risk factors:** the indicators driving your score, such as a high debt-to-income ratio
- **Recommendations:** practical next steps based on your profile
- **Financial ratios:** debt-to-income and credit utilisation at a glance
- **Rule overrides:** even if the model says low risk, hard limits (for example DTI over 60%) raise the alarm

## 🧠 How it works

```
Credit dataset ─► DataPreprocessor ─► RandomForest (model_trainer) ─► risk_model.joblib
                         │                                                  │
              synthesises Income & EMI              risk_engine: ML probability + rule overrides
```

The original dataset has no income or EMI columns, so `data_processor.py` synthesises them from credit limit and bill amounts to demonstrate the feature engineering.

## 🚀 Run it

```bash
pip install -r requirements.txt
python train.py            # trains and saves model/risk_model.joblib
streamlit run app.py       # opens http://localhost:8501
```

Enter your monthly income, expenses, EMIs, credit limit, outstanding balance and recent payment delays, then press **Analyze Risk**.

## 📁 Structure

```
app.py                 Streamlit interface
train.py               Training entry point
src/data_processor.py  Cleaning, feature synthesis and scaling
src/model_trainer.py   Random Forest training
src/risk_engine.py     Scoring, risk factors, rules and recommendations
```

<sub>Dataset: *Default of Credit Card Clients* (UCI Machine Learning Repository).</sub>