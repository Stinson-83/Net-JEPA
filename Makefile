# Net-JEPA — `make help` lists everything.
#
#   make install-prep            preprocessing only (no torch)
#   make install                 everything (preprocessing + training)
#   make test                    all tests (synthetic pcaps; torch tests are skipped without torch)
#   make prep RAW=/path/to/raw   preprocessing steps 1-7 -> data/processed_v2/<run_id>/
PY     ?= python3
DEVICE ?= cpu
CFG    ?= src/netjepa_prep/configs/preprocessing_v2.yaml
RAW    ?= data/raw
RUN    ?=

.DEFAULT_GOAL := help
.PHONY: help install install-prep test prep discover checks train clean

help: ## Show this help
	@awk 'BEGIN{FS=":.*## "} \
	     /^##@/{printf "\n\033[1m%s\033[0m\n", substr($$0,5)} \
	     /^[a-zA-Z0-9_-]+:.*## /{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

##@ Install
install-prep: ## Preprocessing deps only, no torch (netjepa_prep)
	$(PY) -m pip install -r requirements-prep.txt
	$(PY) -m pip install -e .
install: ## Everything: preprocessing + model training (netjepa_prep + netjepa)
	$(PY) -m pip install -r requirements-prep.txt -r requirements.txt
	$(PY) -m pip install -e .[all]

##@ Test
test: ## All tests: preprocessing on synthetic pcaps, package boundary, model side
	PYTHONPATH=src $(PY) -m pytest tests -q

##@ Preprocessing (netjepa_prep)
prep: ## Steps 1-7 on raw captures: make prep RAW=/path/to/raw   (prints the run directory)
	PYTHONPATH=src $(PY) -m netjepa_prep.v2.cli run --config $(CFG) --set paths.raw=$(RAW)
discover: ## SNI/DNS discovery report for domains.yaml: make discover RUN=data/processed_v2/<id>
	PYTHONPATH=src $(PY) -m netjepa_prep.v2.cli discover --run-dir $(RUN)
checks: ## All Step 8 validation checks: make checks RUN=data/processed_v2/<id>
	PYTHONPATH=src $(PY) -m netjepa_prep.v2.cli check all --run-dir $(RUN)

##@ Training (netjepa)
train: ## Pretrain + fine-tune + kNN on a run: make train RUN=data/processed_v2/<id> DEVICE=cuda
	PYTHONPATH=src $(PY) -m netjepa.scripts.train_v2 --run-dir $(RUN) --device $(DEVICE)

##@ Utilities
clean: ## Remove caches and build artifacts
	find . -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf src/*.egg-info *.egg-info .pytest_cache
