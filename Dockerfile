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
# the charter names the box image it hires by hashing uv.lock and Dockerfile.cuda (box_image_tag.py); without them in
# this image both tags were None and every hire fell back to cu128/latest and a uv sync on the box
COPY uv.lock Dockerfile.cuda ./
COPY src ./src
COPY migrations ./migrations

ENV PATH="/app/.venv/bin:${PATH}"

RUN uv sync --frozen --no-dev --extra store --extra cloud --no-install-project \
    && uv pip install --python /app/.venv/bin/python --no-deps --no-cache -e .

RUN addgroup --system appuser && adduser --system --ingroup appuser --home /home/appuser appuser \
    && chown -R appuser:appuser /app

USER appuser

ENV HOST=0.0.0.0
ENV PORT=8787
EXPOSE 8787

CMD ["nothingup", "serve", "--host", "0.0.0.0", "--port", "8787"]
