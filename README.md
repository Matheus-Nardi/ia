# Standardized ML Training Pipeline (SMTP)

Este projeto implementa um framework padronizado para **Engenharia de Machine Learning (MLE)** focado em aprendizado supervisionado, conforme definido no [PRD.md](PRD.md).

## Estrutura do Projeto

*   `data/`: Armazena os datasets (não versionados).
*   `models/`: Armazena modelos localmente de forma temporária.
*   `notebooks/`: Espaço para exploração inicial (EDA).
*   `src/`: Código fonte modular (`train.py`, `preprocess.py`, `utils.py`).
*   `tests/`: Testes unitários para o pipeline.
*   `MLproject`: Configuração de execução do MLflow.
*   `pyproject.toml`: Gestão de dependências via Poetry.

## Como Executar

### Pré-requisitos

*   Python 3.10+
*   MLflow instalado (`pip install mlflow`)
*   Dependências listadas em `pyproject.toml` ou `conda.yaml`.

### Execução via MLflow

Você pode rodar o pipeline inteiro usando o comando padrão do MLflow:

```bash
mlflow run . --experiment-name SMTP_Experiment -P dataset=data/raw/data.csv -P target=target_column
```

### Execução Manual

```bash
python src/train.py --dataset data/raw/data.csv --target target_column --learning_rate 0.05 --n_estimators 200
```

## Monitoramento

Para visualizar os experimentos, métricas e artefatos, inicie a UI do MLflow:

```bash
mlflow ui
```

Acesse em `http://localhost:5000`.
