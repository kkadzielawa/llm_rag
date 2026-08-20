PYTHON ?= python
VENV ?= .venv
PIP := $(VENV)/bin/python -m pip
UV ?= uv
API_TEST_IMAGE ?= llm-rag-api-test

.PHONY: install-dev test test-docker lock docker-build docker-build-clean

$(VENV)/bin/python:
	$(PYTHON) -m venv $(VENV)

install-dev: $(VENV)/bin/python
	$(PIP) install --require-hashes -r requirements/test.lock

test: install-dev
	$(VENV)/bin/pytest -m "not gpu and not live_model"

test-docker:
	docker build --target test --tag $(API_TEST_IMAGE) --file api/Dockerfile .
	docker run --rm $(API_TEST_IMAGE) pytest -c /pytest.ini /tests -m "not gpu and not live_model"

lock:
	$(UV) pip compile --generate-hashes --python-version 3.11 --output-file requirements/runtime.lock requirements/runtime.in
	$(UV) pip compile --generate-hashes --python-version 3.11 --output-file requirements/test.lock requirements/test.in

docker-build:
	docker compose build api-gateway

docker-build-clean:
	docker compose build --no-cache api-gateway
