FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-client \
    rsync \
    git \
    zstd \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml LICENSE README.md alembic.ini ./
COPY src ./src
COPY migrations ./migrations

RUN uv pip install --system --no-cache -e ".[store,cloud]"

ENV HOST=0.0.0.0
ENV PORT=8787
EXPOSE 8787

CMD ["nothingup", "serve", "--host", "0.0.0.0", "--port", "8787"]
