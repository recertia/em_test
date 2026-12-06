FROM python:3.12-slim
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv && uv sync --locked --no-dev
COPY . /workspace
RUN useradd -m tester && chown -R tester /workspace
USER tester
CMD ["python", "-m", "pytest", "tests_hidden/", "-q"]
