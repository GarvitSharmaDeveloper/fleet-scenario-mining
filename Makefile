# macOS can mark files in the venv hidden, and Python 3.12+ then skips the editable-install
# .pth file. Putting src/ on the path directly makes the package importable either way.
export PYTHONPATH := $(CURDIR)/src:$(CURDIR)

# Fleet scenario mining. `make help` lists the targets.

-include local.mk            # machine-specific settings (JAVA_HOME), not committed
-include .env                # optional, see .env.example
export

PY       := .venv/bin/python
SIZE_GB  ?= 0.9
VEHICLES ?= 24

.PHONY: help setup data pipeline rolling score sample test bench bench-no-agent ask eval serve ui clean

help:
	@grep -hE '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n", $$1, $$2}'

setup: ## create .venv and install the project
	@if command -v uv >/dev/null 2>&1; then \
		uv venv --python 3.12 .venv && uv pip install --python $(PY) -e ".[dev]"; \
	else \
		python3 -m venv .venv && $(PY) -m pip install -e ".[dev]"; \
	fi
	@java -version 2>&1 | head -1 || echo "Spark needs a JDK 17: set JAVA_HOME in local.mk"

data: ## generate SIZE_GB of synthetic logs (make data SIZE_GB=40)
	$(PY) -m fleetmine.cli generate --size-gb $(SIZE_GB) --vehicles $(VEHICLES) --outage-day 8

pipeline: ## run the Dagster asset graph for new or changed partitions
	$(PY) -m fleetmine.cli run

rolling: ## generate + process SIZE_GB day by day, deleting raw logs as it goes (small disks)
	$(PY) bench/run_rolling.py --size-gb $(SIZE_GB) --vehicles $(VEHICLES)

score: ## detector precision / recall against ground truth
	$(PY) -m fleetmine.cli score

sample: ## compare the diversity samplers with uniform sampling
	$(PY) -m fleetmine.cli sample --compare

test: ## run the test suite
	$(PY) -m pytest

bench: ## full benchmark: writes bench/results.json and bench/RESULTS.md
	$(PY) bench/run_bench.py --size-gb $(SIZE_GB) --vehicles $(VEHICLES)

bench-no-agent: ## benchmark without the language model
	$(PY) bench/run_bench.py --size-gb $(SIZE_GB) --vehicles $(VEHICLES) --skip-agent

ask: ## make ask Q="how many cut-ins at night?"
	$(PY) -m fleetmine.cli ask "$(Q)"

eval: ## agent accuracy on the development questions
	$(PY) -m fleetmine.cli eval-agent --set dev

serve: ## HTTP API on :8000
	$(PY) -m fleetmine.cli serve

ui: ## Dagster UI (needs: pip install -e ".[ui]")
	$(PY) -m dagster dev -m fleetmine.orchestration.definitions

clean: ## delete generated data
	rm -rf data .pytest_cache
