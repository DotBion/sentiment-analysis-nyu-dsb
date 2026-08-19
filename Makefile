.DEFAULT_GOAL := help
PYTHON ?= python3

.PHONY: help install clean-data eda train all test lint format check reset

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install the package with dev and notebook extras
	$(PYTHON) -m pip install -e ".[dev,notebooks]"

clean-data: ## Build data/processed/sentiment_clean.csv
	social-sentiment clean

eda: ## Write the EDA figures to reports/figures
	social-sentiment eda

train: ## Train every model and write reports/
	social-sentiment train

all: ## Run the whole pipeline: clean, eda, train
	social-sentiment all

test: ## Run the test suite
	$(PYTHON) -m pytest

lint: ## Check formatting and lint rules
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format: ## Apply formatting and autofixes
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

check: lint test ## Lint and test

reset: ## Delete generated data and figures
	rm -rf data/processed/*.csv reports/figures/*.png reports/*.csv reports/*.json
