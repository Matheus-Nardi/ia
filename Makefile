# Configurações Globais do Pipeline SMTP
# Uso: make run CONFIG=experiments/iris/default.yaml

# Configurações de Path
CONFIG ?= experiments/iris/default.yaml
MLFLOW_DB = sqlite:///mlflow.db
ARTIFACT_ROOT = ./mlruns

.PHONY: run list ui clean help

# Executa um experimento
run:
	@echo "=== [RUN] Executando Pipeline com $(CONFIG) ==="
	@mlflow run . \
		--experiment-name $$(grep "^experiment_name:" $(CONFIG) | cut -d ' ' -f 2 | tr -d '"' | tr -d "'") \
		-P config_file=$(CONFIG) --env-manager local

# Lista configurações disponíveis
list:
	@echo "=== [LIST] Experimentos Disponíveis ==="
	@find experiments -name "*.yaml" | sed 's|^|  - |'

# Inicia a UI do MLflow
ui:
	@echo "=== [UI] Iniciando MLflow Dashboard ==="
	@mlflow ui --backend-store-uri $(MLFLOW_DB) --default-artifact-root $(ARTIFACT_ROOT)

# Limpeza
clean:
	@echo "=== [CLEAN] Removendo caches e arquivos temporários ==="
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
	@find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@rm -rf artifacts/
	@echo "Caches e artefatos locais removidos."

# Ajuda
help:
	@echo "SMTP ML Pipeline - Comandos:"
	@echo "  make run [CONFIG=...]    Executa a pipeline via MLflow"
	@echo "  make list               Lista todos os datasets/experimentos"
	@echo "  make ui                 Abre a interface do MLflow"
	@echo "  make clean              Limpa caches de desenvolvimento"
	@echo ""
	@echo "Exemplos:"
	@echo "  make run CONFIG=experiments/iris/complex_model.yaml"
