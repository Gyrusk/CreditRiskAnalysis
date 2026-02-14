# train.py
from src.data_processor import DataPreprocessor
from src.model_trainer import RiskModelTrainer
from sklearn.model_selection import train_test_split

def main():
    # 1. Pipeline: Load Data
    print("Step 1: Loading Data...")
    processor = DataPreprocessor('default of credit card clients.xls')
    df = processor.load_data()
    print(f"Data Loaded. Shape: {df.shape}")

    # 2. Pipeline: Preprocess & Enrich
    print("Step 2: Preprocessing & Feature Engineering...")
    X, y = processor.preprocess_for_training(df)
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training Features: {X_train.shape[1]} features")

    # 3. Pipeline: Train Model
    print("Step 3: Training Model...")
    trainer = RiskModelTrainer()
    trainer.train(X_train, y_train)

    # 4. Pipeline: Evaluate
    print("Step 4: Evaluating Model...")
    trainer.evaluate(X_test, y_test)

    # 5. Pipeline: Save Artifacts
    trainer.save_artifacts()
    print("Done.")

if __name__ == "__main__":
    main()
