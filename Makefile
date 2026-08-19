.DEFAULT_GOAL := help
PYTHON ?= python3

.PHONY: help install clean-data eda train all docs-figures test lint format check reset

DOC_FIGURES := sentiment_distribution.png sentiment_by_hour.png \
               model_comparison.png feature_importance.png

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

docs-figures: ## Refresh the committed figures embedded in the docs
	@for figure in $(DOC_FIGURES); do cp reports/figures/$$figure docs/images/$$figure; done
	@echo "updated docs/images: $(DOC_FIGURES)"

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
