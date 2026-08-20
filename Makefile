PYTHON ?= python
VENV ?= .venv
PIP := $(VENV)/bin/python -m pip
UV ?= uv
API_TEST_IMAGE ?= llm-rag-api-test

.PHONY: install-dev format-check lint type-check test test-docker audit compose-config ci lock docker-build docker-build-clean

$(VENV)/bin/python:
	$(PYTHON) -m venv $(VENV)

install-dev: $(VENV)/bin/python
	$(PIP) install --require-hashes -r requirements/test.lock

format-check: install-dev
	$(VENV)/bin/python -m ruff format --check api tests

lint: install-dev
	$(VENV)/bin/python -m ruff check api tests

type-check: install-dev
	$(VENV)/bin/python -m mypy api/domain api/providers

test: install-dev
	$(VENV)/bin/pytest -m "not gpu and not live_model"

test-docker:
	docker build --target test --tag $(API_TEST_IMAGE) --file api/Dockerfile .
	docker run --rm $(API_TEST_IMAGE) pytest -c /pytest.ini /tests -m "not gpu and not live_model"

audit: install-dev
	$(VENV)/bin/python -m pip_audit --requirement requirements/runtime.lock --strict

compose-config:
	docker compose config

ci: format-check lint type-check test audit compose-config

lock:
	$(UV) pip compile --generate-hashes --python-version 3.11 --output-file requirements/runtime.lock requirements/runtime.in
	$(UV) pip compile --generate-hashes --python-version 3.11 --output-file requirements/test.lock requirements/test.in

docker-build:
	docker compose build api-gateway

docker-build-clean:
	docker compose build --no-cache api-gateway
