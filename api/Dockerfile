FROM python:3.11-slim@sha256:9c900dea9e8fb7e16277c179b555cc72d29a352dbc33cff48ad5a0412fd5bfc7 AS base

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements/runtime.lock /tmp/requirements-runtime.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements-runtime.lock

FROM base AS test

COPY requirements/test.lock /tmp/requirements-test.lock
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements-test.lock

COPY api/ /app
COPY pyproject.toml /pyproject.toml
COPY pytest.ini /pytest.ini
COPY tests/ /tests
ENV PYTHONPATH=/app:/

CMD ["pytest", "-c", "/pytest.ini", "/tests"]

FROM base AS runtime

COPY api/ /app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
