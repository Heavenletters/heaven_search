FROM python:3.12-slim

WORKDIR /app

# curl is used by the container healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Local embeddings (torch CPU + sentence-transformers, ~2.5 GB) are opt-in:
# the OpenAI backend never imports them, and building them on a fresh host takes
# far longer than the rest of the image. Build with --build-arg INSTALL_LOCAL=1
# for offline / fallback deployments.
ARG INSTALL_LOCAL=0
COPY requirements-local.txt .
RUN if [ "$INSTALL_LOCAL" = "1" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir -r requirements-local.txt; \
    fi

COPY src/ ./src/
COPY scripts/ ./scripts/

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
