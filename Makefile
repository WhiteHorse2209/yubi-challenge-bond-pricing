.PHONY: setup lint typecheck test bench serve run clean

UV ?= uv

setup:
	$(UV) sync --frozen --python 3.12

lint:
	$(UV) run --frozen ruff check src tests bench
	$(UV) run --frozen ruff format --check src tests bench

typecheck:
	$(UV) run --frozen mypy src tests

test:
	$(UV) run --frozen pytest --cov=src/pricing --cov=src/daycount --cov=src/schedule --cov-report=term-missing

bench:
	$(UV) run --frozen python bench/run_benchmarks.py

serve:
	$(UV) run --frozen uvicorn api.app:app --host 0.0.0.0 --port 8000

run:
	@$(UV) sync --frozen --python 3.12
	@$(UV) run --frozen python -m cli.main demo

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
