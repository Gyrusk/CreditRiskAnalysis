# src/model_trainer.py
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import os

class RiskModelTrainer:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.output_dir = "model"
        
    def train(self, X, y):
        print("Training Random Forest Classifier...")
        self.model.fit(X, y)
        print("Training complete.")

    def evaluate(self, X_test, y_test):
        y_pred = self.model.predict(X_test)
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification Report:\n", classification_report(y_test, y_pred))

    def save_artifacts(self, model_path="risk_model.joblib"):
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        full_path = os.path.join(self.output_dir, model_path)
        joblib.dump(self.model, full_path)
        print(f"Model saved to {full_path}")
