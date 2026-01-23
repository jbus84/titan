.PHONY: help pipeline train mrm test clean install

# Default target
all: help

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

pipeline: ## Run the full Titan Forge pipeline (Train -> Validate -> Report -> Promote)
	python3 -m src.forge.pipeline

train: ## Run standalone training (src.forge.train)
	python3 -m src.forge.train

mrm: ## Run MRM Report on the latest candidate (Fast, includes Monte Carlo)
	python3 scripts/run_mrm_manually.py

test: ## Run unit tests using pytest
	pytest tests/

clean: ## Cleanup cache, temp files, and build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info

install: ## Install dependencies from requirements.txt
	pip install -r requirements.txt

tms-start: ## Start the Trade Management Service (Port 8001)
	python3 scripts/start_tms.py

start-all: ## Start BOTH Prediction API and TMS
	python3 scripts/start_services.py

tms-migrate: ## Initialize TMS database
	python3 -c "from src.tms.database import init_db; init_db(); print('TMS Database initialized.')"

deploy-cbot: ## Deploy cBot code to cTrader Robots directory
	python3 scripts/deploy_cbot.py

