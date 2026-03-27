import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple

def load_data(path: str) -> pd.DataFrame:
    """Load dataset from path."""
    return pd.read_csv(path)

def preprocess_data(df: pd.DataFrame, target: str, test_size: float = 0.2, val_size: float = 0.1, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split and preprocess data."""
    X = df.drop(columns=[target])
    y = df[target]

    # Split into Train, Test, and Validation
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Adjust val_size to be relative to the full dataset
    val_rel_size = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_rel_size, random_state=random_state)

    return X_train, X_val, X_test, y_train, y_val, y_test
