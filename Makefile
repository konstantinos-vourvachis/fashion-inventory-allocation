PY ?= python
CONFIG ?= configs/default.yaml

.PHONY: setup lint format test test-fast optimize simulate evaluate evaluate-small dashboard sample-data docker-build ci

setup:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.lock && pip install -e . --no-deps

lint:
	ruff check src tests app scripts

format:
	ruff format src tests app scripts && ruff check --fix src tests app scripts

test:
	$(PY) -m pytest

test-fast:
	$(PY) -m pytest -m "not slow"

optimize:            ## solve and compare the allocation strategies for one simulated world
	$(PY) -m src.optimization.run --seed 42 --config $(CONFIG)

simulate:            ## full Monte Carlo evaluation: 8 scenarios x 30 held-out seeds x 5 policies + sensitivity (~20-30 min on 4 cores)
	$(PY) -m src.evaluation.run_all --config $(CONFIG) --out reports

evaluate: simulate

evaluate-small:      ## small deterministic run used by CI
	$(PY) scripts/ci_deterministic_sim.py

dashboard:
	streamlit run app/streamlit_app.py

sample-data:
	$(PY) -m src.data.make_sample --seed 42 --out data/sample

docker-build:
	docker build -t fashion-allocation .

ci: lint test-fast evaluate-small
