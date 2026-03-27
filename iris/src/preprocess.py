import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple

def load_data() -> Tuple[np.ndarray, np.ndarray]:
    """Load dataset from sklearn."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    X, y = iris.data, iris.target
    return X, y

def preprocess_data(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, val_size: float = 0.2, random_state: int = 42):
    """Split and preprocess data."""
    
    # Scale first as per original notebook
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split into Train, Test, and Validation
    X_temp, X_test, y_temp, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=random_state, stratify=y)
    
    # Validation size relative to the remaining training data
    val_rel_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_rel_size, random_state=random_state, stratify=y_temp)

    # Convert to PyTorch tensors
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_val_tensor = torch.FloatTensor(X_val).to(device)
    y_val_tensor = torch.LongTensor(y_val).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_test_tensor = torch.LongTensor(y_test).to(device)

    # Prepare dataframes for MLflow artifacts
    columns = [f"feat_{i}" for i in range(X.shape[1])]
    df_train = pd.DataFrame(X_train, columns=columns)
    df_train['target'] = y_train
    df_val = pd.DataFrame(X_val, columns=columns)
    df_val['target'] = y_val
    df_test = pd.DataFrame(X_test, columns=columns)
    df_test['target'] = y_test

    datasets = {
        "train": df_train,
        "val": df_val,
        "test": df_test
    }

    return (X_train_tensor, X_val_tensor, X_test_tensor, 
            y_train_tensor, y_val_tensor, y_test_tensor, 
            device, scaler, datasets)
