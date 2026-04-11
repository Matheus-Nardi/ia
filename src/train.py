import argparse
import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np

from preprocess import load_data, preprocess_data
from utils import calculate_calc_classification_metrics, plot_confusion_matrix, plot_training_history

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_accuracy(outputs, targets):
    _, predicted = torch.max(outputs.data, 1)
    total = targets.size(0)
    correct = (predicted == targets).sum().item()
    return 100 * correct / total

import yaml

def load_config(config_path):
    if not config_path or not os.path.exists(config_path):
        return {}
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_args():
    parser = argparse.ArgumentParser(description="SMTP: ML Training Pipeline for Iris MLP")
    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--hidden_size", type=int)
    parser.add_argument("--num_epochs", type=int)
    parser.add_argument("--random_state", type=int)
    parser.add_argument("--test_size", type=float)
    parser.add_argument("--val_size", type=float)
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load config from YAML
    config = load_config(args.config)
    
    # Standardize experiment name (only if not running via 'mlflow run')
    if "MLFLOW_RUN_ID" not in os.environ:
        experiment_name = config.get("experiment_name", "Default")
        mlflow.set_experiment(experiment_name)
    
    # Merge values: CLI > YAML > Default
    # Extract sections from YAML
    train_config = config.get("train", {})
    data_config = config.get("data", {})
    
    # Final params
    params = {
        "learning_rate": args.learning_rate or train_config.get("learning_rate", 0.001),
        "hidden_size": args.hidden_size or train_config.get("hidden_size", 4),
        "num_epochs": args.num_epochs or train_config.get("num_epochs", 200),
        "random_state": args.random_state or train_config.get("random_state", 42),
        "test_size": args.test_size or data_config.get("test_size", 0.2),
        "val_size": args.val_size or data_config.get("val_size", 0.2)
    }

    # Log description/objective if available
    description = config.get("description", "No objective specified.")
    mlflow.set_tag("objective", description)
    
    # Set seed for reproducibility
    torch.manual_seed(params["random_state"])
    np.random.seed(params["random_state"])
    
    os.makedirs("artifacts", exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dynamic data loading based on config
    source = data_config.get("source", "iris")
    csv_path = data_config.get("csv_path", None)
    X, y = load_data(source=source, csv_path=csv_path)
    
    train_model(params, device, None, X, y)

def train_model(params, device, scaler, X, y):
    (X_train, X_val, X_test, 
     y_train, y_val, y_test, 
     device, scaler, datasets) = preprocess_data(
        X, y, 
        test_size=params["test_size"], 
        val_size=params["val_size"], 
        random_state=params["random_state"]
    )
    
    # Save datasets as CSV artifacts
    for name, df in datasets.items():
        csv_path = f"artifacts/{name}_dataset.csv"
        df.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path, "datasets")
    
    input_size = X.shape[1]
    num_classes = len(np.unique(y))
    
    mlflow.log_params(params)
    mlflow.log_params({
        "input_size": input_size,
        "num_classes": num_classes,
        "dataset_rows": len(y)
    })
    
    model = MLP(input_size, params["hidden_size"], num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=params["learning_rate"])
    
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    print("Iniciando treinamento...")
    for epoch in range(params["num_epochs"]):
        model.train()
        train_outputs = model(X_train)
        train_loss = criterion(train_outputs, y_train)
        
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val)
            
            train_acc = calculate_accuracy(train_outputs, y_train)
            val_acc = calculate_accuracy(val_outputs, y_val)
            
            train_losses.append(train_loss.item())
            val_losses.append(val_loss.item())
            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)
            
            mlflow.log_metric("train_loss", train_loss.item(), step=epoch)
            mlflow.log_metric("val_loss", val_loss.item(), step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)
    
    print("Treinamento concluido!")
    
    # Test evaluation
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test)
        test_proba = torch.softmax(test_outputs, dim=1).cpu().numpy()
        _, y_pred = torch.max(test_outputs.data, 1)
        y_pred = y_pred.cpu().numpy()
        y_test_numpy = y_test.cpu().numpy()
        test_loss = criterion(test_outputs, y_test).item()
        test_acc = calculate_accuracy(test_outputs, y_test)
    
    metrics = calculate_calc_classification_metrics(y_test_numpy, y_pred, test_proba)
    # add test_loss and test_acc
    metrics["test_loss"] = test_loss
    metrics["test_acc"] = test_acc
    mlflow.log_metrics({"test_" + k: v for k, v in metrics.items()})
    
    print(f"Resultados Finais: Acuracia no teste: {test_acc:.2f}%, Loss: {test_loss:.4f}")
    
    plot_confusion_matrix(y_test_numpy, y_pred, output_path="artifacts/confusion_matrix.png")
    plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies, output_path="artifacts/training_history.png")
    
    # Log model first to get a URI for evaluation
    signature = mlflow.models.infer_signature(X_train.cpu().numpy(), y_pred)
    model_info = mlflow.pytorch.log_model(model, "model", signature=signature)
    model_uri = model_info.model_uri

    # Formal Evaluation for 'Evaluation runs' tab
    print("Registrando avaliação formal no MLflow...")
    # Create an MLflow Dataset object
    # Ensure float32 for features and 1D int32 for target
    test_df = datasets["test"].copy()
    feature_cols = [c for c in test_df.columns if c != "target"]
    test_df[feature_cols] = test_df[feature_cols].astype("float32")
    test_df["target"] = test_df["target"].astype("int32")
    
    mlflow_test_data = mlflow.data.from_pandas(
        test_df, 
        targets="target", 
        name="iris_test_set"
    )
    
    # Log the dataset to the run for general visibility
    mlflow.log_input(mlflow_test_data, context="testing")

    # Use mlflow.evaluate to populate the Evaluation Runs tab
    # We pass the pre-calculated 1D predictions and ensure they are 1D
    y_test_flattened = y_test_numpy.flatten()
    y_pred_flattened = y_pred.flatten()
    
    print(f"Shapes para avaliação: True={y_test_flattened.shape}, Pred={y_pred_flattened.shape}")
    
    try:
        mlflow.evaluate(
            model=model_uri,
            data=mlflow_test_data,
            model_type="classifier",
            evaluator_config={"log_model_explainability": False},
            predictions=y_pred_flattened
        )
        print("Avaliação concluída!")
    except Exception as e:
        print(f"Erro na avaliação formal (mlflow.evaluate): {e}")
        print("As métricas manuais já foram registradas e os artefatos estão salvos.")

if __name__ == "__main__":
    main()
