# Standardized ML Training Pipeline (SMTP)

Este repositório contém um framework profissional para **Engenharia de Machine Learning**, focado na reprodutibilidade e rastreabilidade de experimentos utilizando **MLflow** e **PyTorch**.

## 📂 Estrutura Organizada

```
.
├── src/                # Código-fonte principal (Modular e Genérico)
│   ├── train.py        # Script de treinamento (suporta múltiplos modelos)
│   ├── preprocess.py   # Ingestão de dados (Sklearn, CSV, etc)
│   └── utils.py        # Helpers de métricas e gráficos
├── experiments/        # Configurações YAML organizadas por projeto
│   └── iris/           # Experimentos para o dataset Iris
├── notebooks/          # Exploração inicial (EDAs)
│   ├── iris/
│   └── phishing/
├── data/               # Datasets brutos (não versionados)
├── models/             # Exportações locais de modelos
├── MLproject           # Configuração de entrada única do MLflow
└── Makefile            # Automação de tarefas
```

## 🚀 Como Utilizar

### 1. Requisitos
- Python 3.10+
- Ambiente virtual configurado (`venv_ia`)

### 2. Rodando um Experimento
A estrutura agora permite rodar qualquer configuração a partir da raiz:

```bash
# Rodar Baseline do Iris
make run CONFIG=experiments/iris/default.yaml

# Rodar Modelo Complexo do Iris
make run CONFIG=experiments/iris/complex_model.yaml
```

### 3. Visualizando o Dashboard
O MLflow centraliza todos os experimentos, independente do dataset:

```bash
make ui
```
Acesse em `http://localhost:5000`.

## 🛠️ Expansão para Novos Projetos
Para adicionar uma nova aplicação (ex: *Wine Dataset*):
1. Crie uma pasta `experiments/wine/`.
2. Adicione um arquivo `.yaml` definindo `data.source: "wine"`.
3. Execute `make run CONFIG=experiments/wine/config.yaml`.

O pipeline cuidará automaticamente do log de métricas, parâmetros e artefatos.
