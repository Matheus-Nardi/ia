import numpy as np
import pandas as pd
import argparse
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
# In a real scenario, this would be more flexible for classification/regression
from xgboost import XGBClassifier
from preprocess import load_data, preprocess_data
from utils import (
    calculate_calc_classification_metrics, 
    plot_confusion_matrix, 
    plot_feature_importance
)
import os

def parse_args():
    parser = argparse.ArgumentParser(description="SMTP: ML Training Pipeline")
    parser.add_argument("--dataset", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--target", type=str, required=True, help="Target column name")
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--random_state", type=int, default=42)
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Ensure artifacts directory exists
    os.makedirs("artifacts", exist_ok=True)

    # Initialize MLflow experiment
    mlflow.set_experiment("SMTP_Experiment")

    with mlflow.start_run() as run:
        # Load and Preprocess Data
        df = load_data(args.dataset)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(
            df, args.target, random_state=args.random_state
        )

        # Log parameters
        mlflow.log_params({
            "learning_rate": args.learning_rate,
            "n_estimators": args.n_estimators,
            "random_state": args.random_state,
            "dataset_rows": len(df)
        })

        # Train Model
        model = XGBClassifier(
            learning_rate=args.learning_rate,
            n_estimators=args.n_estimators,
            random_state=args.random_state
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        # Evaluate on Test Set
        y_pred = model.predict(X_test)
        
        # Calculate and log metrics
        metrics = calculate_calc_classification_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)

        # Plot and log visualizations
        plot_confusion_matrix(y_test, y_pred, output_path="artifacts/confusion_matrix.png")
        plot_feature_importance(model, X_train.columns, output_path="artifacts/feature_importance.png")

        # Register model signature and save
        signature = mlflow.models.infer_signature(X_train, y_pred)
        mlflow.sklearn.log_model(model, "model", signature=signature)

        print(f"Run completed. Metrics: {metrics}")

if __name__ == "__main__":
    main()
