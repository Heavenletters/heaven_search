.PHONY: install test test-auth dev build up down shell ingest ingest-vertex ingest-openai ingest-local embed-openai password user export-d5 query

# Load .env if it exists
ifneq (,$(wildcard ./.env))
    include .env
    export
endif

# Install dependencies in a virtual environment
install:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt
	@echo ""
	@echo "✓ Installation complete."
	@echo "  Embedding models download on first use."

# Run the end-to-end test
test:
	./venv/bin/python scripts/test_auth.py

# Start API server in development mode
dev:
	HEAVEN_API_KEY=dev-key ALLOW_STATIC_API_KEY=1 ./venv/bin/uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Docker
build:
	docker compose build

up:
	docker compose up -d

down:
	docker compose down

shell:
	docker compose exec heaven-search bash

# ── Ingestion ───────────────────────────────────────────────────────

# Ingest with Vertex AI (cloud) — best quality, needs VERTEX_API_KEY
# Usage: make ingest-vertex FILES="data/batch_*.json"
ingest-vertex:
	./venv/bin/python -m src.ingest $(FILES) --backend vertex

# Ingest with OpenAI embeddings (needs OPENAI_API_KEY)
# Usage: make ingest-openai FILES="data/corpus/d5-*/batch-*.json"
ingest-openai:
	./venv/bin/python -m src.ingest $(FILES) --backend openai

# Embed rows already in docs.db with OpenAI (resumable)
embed-openai:
	./venv/bin/python scripts/embed_openai_from_db.py

# Export the published English letters from the Drupal 5 database
# Usage: make export-d5 OUT=data/corpus/d5-$(shell date +%Y%m%d) COMPARE=data/docs.db
export-d5:
	./venv/bin/python scripts/export_d5_corpus.py --out $(or $(OUT),data/corpus/d5-export) $(if $(COMPARE),--compare $(COMPARE))

# Ingest with local bge-base-en-v1.5 (~438MB download, 768-dim)
# Usage: make ingest-local FILES="data/batch_*.json"
ingest-local:
	./venv/bin/python -m src.ingest $(FILES) --backend local

# Ingest with MiniLM (384-dim, legacy, ~80MB)
# Usage: make ingest-minilm FILES="data/batch_*.json"
ingest-minilm:
	./venv/bin/python -m src.ingest $(FILES) --backend minilm

# Backward-compatible: uses default backend (vertex)
# Usage: make ingest FILES="data/batch_001.json data/batch_002.json"
ingest:
	./venv/bin/python -m src.ingest $(FILES)

# ── Utilities ───────────────────────────────────────────────────────

# Add or update an account in users.json
# Usage: make user U=san R=admin
user:
	./venv/bin/python scripts/hash_password.py --user $(or $(U),admin) --role $(or $(R),admin) --file users.json

# Legacy: print a bcrypt hash
password:
	@read -p "Admin password: " PASS; \
	./venv/bin/python scripts/hash_password.py "$$PASS"

# CLI search shortcut
# Usage: make query Q="creating community" TOP=5
query:
	./venv/bin/python -m src.cli search "$(Q)" --top $(or $(TOP),10)

# Database statistics
# Usage: make stats
stats:
	./venv/bin/python -m src.cli stats
