# ── build stage ───────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── runtime stage ─────────────────────────────────────────────────────────────
FROM python:3.11-slim

# curl is needed for the docker-compose healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# copy installed packages from builder
COPY --from=builder /install /usr/local

# copy application code
COPY . .

EXPOSE 8050

# --preload: model is loaded once in the master process, then workers fork
# without re-reading the 2M-row dataset — keeps memory sane
CMD ["sh", "-c", \
     "gunicorn app:server \
      --workers ${WORKERS:-1} \
      --bind 0.0.0.0:8050 \
      --timeout 120 \
      --preload \
      --access-logfile - \
      --error-logfile -"]
