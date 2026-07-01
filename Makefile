.PHONY: dev ci lint test eval demo gradcheck clean

PY ?= /opt/homebrew/bin/python3.12
VENV = .venv
BIN = $(VENV)/bin

dev:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q -e ".[dev]"

lint:
	$(BIN)/ruff check src tests

test:
	$(BIN)/pytest

eval:
	$(BIN)/lora eval

demo:
	$(BIN)/lora demo

gradcheck:
	$(BIN)/lora gradcheck

ci: lint test eval

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache **/__pycache__
