# Heavenletters Search

Semantic, keyword and hybrid search over the 6,620 published Heavenletters, with
an `/analyze` endpoint that answers a question grounded in the letters it finds.

- **Semantic** — meaning-based search using vector embeddings.
- **Keyword** — SQLite FTS5 with BM25 ranking; quoted phrases are a hard filter.
- **Hybrid** — reciprocal rank fusion of both, weighted 70/30 toward semantic.
- **`/analyze`** — retrieves the best letters and has an LLM answer from them, with sources.

The corpus is the published English Heavenletters from the Drupal 5 site, which
is the source of truth for the letter text.

## Architecture

```
FastAPI (port 8000)
├── src/main.py        — routes: /search, /documents/{id}, /stats, /analyze, /share, /health,
│                        /auth/login, /auth/refresh
├── src/search.py      — semantic, keyword and hybrid search with RRF
├── src/embedder.py    — backends: openai (default), vertex, local (bge-base), minilm
├── src/store.py       — SQLite + FTS5 + one .npy vector matrix per backend
├── src/ingest.py      — batch JSON ingestion with embedding
├── src/auth.py        — user accounts, JWT, roles, rate limits
├── src/ui/index.html  — single-page UI served at /
└── scripts/           — corpus export, embedding, account and test helpers
```

## Quick start

```bash
cp .env.example .env
# edit .env: HEAVEN_JWT_SECRET, OPENAI_API_KEY, USERS_FILE, DEEPSEEK_API_KEY
```

Create the accounts file before starting the container (a missing bind-mount
target becomes a directory and the server then cannot read it):

```bash
python3 scripts/hash_password.py --user san --role admin --file users.json
# prompts for a password; add more people with --role member
```

Build and run:

```bash
docker compose up -d --build
curl http://localhost:8000/health?probe=1
```

The compose file expects an external docker network called `docker_backend`
(set `DOCKER_NETWORK` to change it, or `docker network create docker_backend`).

## The corpus: exporting from Drupal 5

`scripts/export_d5_corpus.py` reads the published English letters from the
Drupal 5 database and writes ingest batches plus a manifest. It needs `pymysql`
(in `requirements.txt`).

```bash
D5_DB_URL=mysql://user:pass@host:3306/heaven \
  python3 scripts/export_d5_corpus.py --out data/corpus/d5-YYYYMMDD \
  [--compare path/to/old/docs.db]
```

What it does:

- Selects `node.type = 'heavenletters'`, `node.status = 1`, the current revision
  (`node.vid`), English localisation (`localizernode.language = 'eng'`; note the
  older exporter used a `locale` column), publish number, publish date and
  `url_alias` permalink.
- Strips inline HTML to the text a reader sees. The site adds links, `em`,
  `strong`, `span`, `cite` and `blockquote`; the link targets are kept in
  `metadata.links`, so a cross-reference is not lost.
- Decodes HTML entities and normalises line endings to LF.
- Writes `batch-NNNN-*.json` (arrays of 100) in the ingest format plus
  `manifest.json`: counts, a per-letter sha256, a whole-corpus checksum, warnings
  (empty text, a raw `<?php` fragment, missing permalink or publish number) and,
  with `--compare`, a diff against an older `docs.db`.

`--compare` normalises whitespace on both sides before comparing, so a
whitespace tidy-up does not read as a text change.

## Ingesting and embedding

```bash
# Ingest a freshly exported corpus into a fresh data directory
docker compose exec heaven-search python3 -m src.ingest \
  "data/corpus/d5-*/batch-*.json" --backend openai
```

`src/ingest.py` refuses to append to a populated `docs.db` (an `INSERT OR IGNORE`
on a repeated external id would still append a vector and shift every row after
it). A corpus rebuild goes into a fresh data directory.

To embed rows that are already in `docs.db` without re-ingesting:

```bash
docker compose exec heaven-search python3 scripts/embed_openai_from_db.py
```

Resumable (checkpoints to a `.part` file), verifies row alignment, and prints
tokens used and estimated cost.

### Embedding backends

| `EMBEDDING_BACKEND` | Model | Dim | Needs |
|---|---|---|---|
| `openai` (default) | `text-embedding-3-large` at `OPENAI_EMBED_DIM` (1024) | 1024 | `OPENAI_API_KEY` |
| `vertex` | Google `text-embedding-004` | 768 | `VERTEX_API_KEY`, `VERTEX_PROJECT` |
| `local` | `BAAI/bge-base-en-v1.5` | 768 | torch + `requirements-local.txt` |
| `minilm` | `all-MiniLM-L6-v2` | 384 | torch + `requirements-local.txt` |
| `auto` | Vertex with local fallback | 768 | both |

Each backend writes its own `data/embeddings_<suffix>.npy` over the same
`docs.db`; a query is only ever compared against vectors from the same model and
dimension. The Docker image does not install torch by default (~2.5 GB); build
with `--build-arg INSTALL_LOCAL=1` when you need the local backends.

Measured for the 6,620-letter corpus with OpenAI: ~5.4 M tokens, about $0.70 at
`text-embedding-3-large` prices. The `ingest.py` path embeds per batch and took
about 12 minutes; `embed_openai_from_db.py` batches by token estimate and is
faster.

## Accounts and access

Accounts live in a JSON file (`USERS_FILE`, mounted at `/run/secrets/users.json`):

```json
{"users": [
  {"username": "san", "password_hash": "$2b$...", "role": "admin", "active": true, "note": ""},
  {"username": "reader", "password_hash": "$2b$...", "role": "member", "active": true}
]}
```

- **admin** — everything, including `/analyze` and creating share links.
- **member** — search and read the documents, and `/analyze` within the rate limit.
- The file is read on each request, so adding, changing or deactivating a user
  takes effect immediately; no restart.

### Adding a user

```bash
python3 scripts/hash_password.py --user alice --role member --file users.json
# prompts for the password (or pass --password '...', minimum 8 characters)
```

### Resetting a password

Run the same command for the existing username; it replaces the hash in place.
The server picks it up on the next request. **Existing tokens stay valid until
they expire** (24 hours by default, `HEAVEN_TOKEN_HOURS`), because a JWT is
self-contained. To cut someone off immediately, set `"active": false`:

```bash
# reset the password
python3 scripts/hash_password.py --user san --role admin --file users.json

# or disable the account outright (no password needed; existing tokens stop working)
python3 scripts/hash_password.py --user alice --deactivate --file users.json

# see who exists, without hashes
python3 scripts/hash_password.py --list --file users.json
```

If the file is on the container mount, run the command against that path, e.g.
`--file /run/secrets/users.json` inside the container, then nothing else is
needed. `users.json` must be readable by the container and should be mode 600.

### Recovery: locked out

There is no email reset or recovery endpoint by design. With access to the
server filesystem:

1. Write a new hash for the admin account with the command above.
2. If you also lost the JWT secret, set a new `HEAVEN_JWT_SECRET` (24+ random
   characters) and restart; every old token becomes invalid.

### Other access rules

- `HEAVEN_API_KEY` is honoured only when `ALLOW_STATIC_API_KEY=1`; off by default
  so a deployment cannot accept a known key like `dev-key`.
- **Save (the button in the search bar)**: creation is admin-only and writes two
  files under `data/`: `shared/<slug>.html` (the readable page) and
  `saved/<slug>.json` (the record: query, time, mode, model, api, analysis,
  sources, results). The slug is 128 random bits, so the link itself is the
  capability. `GET /saved` (bearer) lists saved items newest first; the UI's
  "saved" link shows that list. `GET /share/<slug>` serves the page and
  `GET /share/<slug>?format=md` returns a Markdown file with front matter for
  download. `SHARE_PUBLIC=0` makes both require a bearer token (usable from curl,
  not from a browser navigation). Set `PUBLIC_BASE_URL=https://your.domain` when
  the API should hand back an absolute URL; left empty it returns
  `/share/<slug>` and the UI resolves it against the page origin, which carries
  the scheme, so an HTTPS deployment gets HTTPS links with no configuration.
  Over plain http the browser clipboard API is unavailable, so the toast shows
  the link in a selectable field instead.
- Rate limits per user: `/search` 120 per minute, `/analyze` 10 per hour
  (`RATE_SEARCH_PER_MIN`, `RATE_ANALYZE_PER_HOUR`). In-process; they reset on restart.
- The server refuses to start with a placeholder or short `HEAVEN_JWT_SECRET`, or
  with no active account.

## Health and failure behaviour

`GET /health` reports the state of the active embedder and its vector store:

```json
{"documents": 6620, "backend": "openai", "model": "text-embedding-3-large",
 "embedder_dim": 1024, "store": "embeddings_openai.npy", "vectors_rows": 6620,
 "dim_match": true, "embedder_available": true}
```

`GET /health?probe=1` makes one small embedding call and adds
`{"embed_ok": true, "dim": 1024, "ms": ...}`. Ready means the embedder answered,
not that a file exists.

When the embedder or its vectors are unavailable, `/search` with `mode=semantic`
or `hybrid` answers **503** with a reason, and `mode=keyword` keeps working. A
vector file written after the server started is picked up without a restart.

## API usage

```bash
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"san","password":"yourpassword"}' | jq -r .access_token)

curl "http://localhost:8000/search?q=divine+love+in+everyday+life&mode=hybrid&top=5" \
  -H "Authorization: Bearer $TOKEN"

curl -X POST http://localhost:8000/analyze \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query": "What do Heavenletters say about finding purpose?", "top_k": 5}'
```

## Tests

```bash
python3 scripts/test_auth.py     # auth matrix: 25 checks, real HTTP layer
```

Covers: no token → 401 on every data route, bad/expired token → 401, wrong
password → 401, inactive account → 401, retired static key → 401, member vs admin
on `/share`, `SHARE_PUBLIC=0`, semantic 503 with no vectors, `/health` names the
backend and leaks no secret, per-user rate limiting, and the startup guards.

## Integration

Designed to sit behind an Astro or Keystone.js frontend. See
[docs/INTEGRATION.md](docs/INTEGRATION.md) for wiring guides. The deployment
spec for the embedding and access work is
[docs/SPEC-openai-auth-test-deploy.md](docs/SPEC-openai-auth-test-deploy.md).

## Requirements

- Python 3.12+ (Docker image `python:3.12-slim`)
- `pymysql` for the d5 corpus export; `OPENAI_API_KEY` for the default embedder
- `DEEPSEEK_API_KEY` for `/analyze`
- Vector index: 27 MB at 1,024 dims for 6,620 letters; `docs.db` ~37 MB
- Docker recommended (2 GB memory limit)

## License

Proprietary — All rights reserved. Heavenletters content is copyright Godwriting
International Society of Heaven Ministries.
