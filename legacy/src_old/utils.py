import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import mlflow
import os

def calculate_calc_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None) -> dict:
    """Calculate and log classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted'),
        "recall": recall_score(y_true, y_pred, average='weighted'),
        "f1_score": f1_score(y_true, y_pred, average='weighted')
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba, multi_class='ovr')
    return metrics

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate and log regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    metrics = {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2_score": r2_score(y_true, y_pred)
    }
    return metrics

def plot_confusion_matrix(y_true, y_pred, output_path="artifacts/confusion_matrix.png"):
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(output_path)
    plt.close()
    mlflow.log_artifact(output_path)

def plot_feature_importance(model, feature_names, output_path="artifacts/feature_importance.png"):
    """Plot feature importance."""
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)
    plt.figure(figsize=(10, 7))
    plt.barh(range(len(sorted_idx)), importances[sorted_idx], align='center')
    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])
    plt.title('Feature Importance')
    plt.savefig(output_path)
    plt.close()
    mlflow.log_artifact(output_path)
