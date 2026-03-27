# Configurações de Projeto
PROJECT ?= iris
CONFIG ?= experimentos/default.yaml

# MLflow Configs
MLFLOW_DB = sqlite:///mlflow.db
ARTIFACT_ROOT = ./mlruns

.PHONY: run list ui clean help

# Executa um experimento no projeto especificado
# Uso: make run PROJECT=iris CONFIG=experimentos/default.yaml
run:
	@echo "=== [RUN] Executando $(PROJECT) com $(CONFIG) ==="
	@cd $(PROJECT) && mlflow run . \
		--experiment-name $$(grep "^experiment_name:" $(CONFIG) | cut -d ' ' -f 2 | tr -d '"' | tr -d "'") \
		-P config_file=$(CONFIG) --env-manager local

# Lista configurações (YAMLs) disponíveis no projeto
list:
	@echo "=== [LIST] Configurações em $(PROJECT)/experimentos/ ==="
	@ls $(PROJECT)/experimentos/*.yaml 2>/dev/null | sed "s|^$(PROJECT)/experimentos/||" | sed 's|^|  - |' || echo "Nenhum YAML encontrado."

# Inicia a UI do MLflow no contexto do projeto
ui:
	@echo "=== [UI] Iniciando MLflow para o projeto $(PROJECT) ==="
	@cd $(PROJECT) && mlflow ui --backend-store-uri $(MLFLOW_DB) --default-artifact-root $(ARTIFACT_ROOT)

# Limpeza de arquivos temporários e caches
clean:
	@echo "=== [CLEAN] Removendo caches e arquivos temporários ==="
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
	@find . -type d -name ".pytest_cache" -exec rm -rf {} +
	@echo "Caches removidos."

# Ajuda
help:
	@echo "Pipeline ML - Comandos Disponíveis:"
	@echo "  make run [PROJECT=...] [CONFIG=...]  Executa a pipeline via MLflow"
	@echo "  make list [PROJECT=...]              Lista YAMLs de experimentos"
	@echo "  make ui [PROJECT=...]                Abre a interface do MLflow"
	@echo "  make clean                           Limpa caches de Python/Jupyter"
	@echo ""
	@echo "Exemplos:"
	@echo "  make run PROJECT=iris"
	@echo "  make list PROJECT=iris"
