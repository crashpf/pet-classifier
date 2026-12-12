FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /uvx /bin/

WORKDIR /code

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

COPY COPY models/champion.pt models/champion.json models/
COPY src/ src/
COPY app/ app/

COPY README.md README.md
RUN uv sync --locked --no-dev

ENV PATH="/code/.venv/bin/:$PATH"

EXPOSE 8000

CMD ["fastapi", "run", "app/main.py", "--port", "8000"]