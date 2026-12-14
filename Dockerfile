FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml LICENSE README.md alembic.ini ./
COPY src ./src
COPY migrations ./migrations

RUN uv pip install --system --no-cache ".[store]" 2>/dev/null || uv pip install --system --no-cache .

ENV HOST=0.0.0.0
ENV PORT=8787
EXPOSE 8787

CMD ["nothingup", "serve", "--host", "0.0.0.0", "--port", "8787"]
