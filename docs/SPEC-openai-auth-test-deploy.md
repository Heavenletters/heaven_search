# Spec: OpenAI embeddings, privileged access, and a test deployment

Status: approved by San 2026-12-14, work not started.
Issues covered: the embedding backend, the auth model, and where the app runs while
it is being tested.

## Why this now

Semantic and hybrid search have been down since 2026-08-24: the Vertex AI project's
billing was disabled, and the local fallback (bge-base) was never installed in the
container, so `AutoEmbedder` falls over and every semantic/hybrid/analyze request
fails. `/health` reports `vertex_ready: true` throughout, because it reports
"a vector file exists", not "the embedder answers". Keyword search is the only mode
that has worked.

DeepSeek was considered as a replacement. Checked 2026-12-14 against their live
`/models`: `deepseek-flash` and `deepseek-v4-pro`, both text-in/text-out.
`POST /v1/embeddings` returns 404. DeepSeek has no embedder.

OpenAI was checked with a live key: `text-embedding-3-large`, `text-embedding-3-small`
and legacy `ada-002` are available and permitted.

## Decisions taken

- **Corpus: the 6,620 Heavenletters, and nothing else.** No documents, no blog
  posts, no correspondence. The published letter text on the d5 site is the source
  of truth.
- **OpenAI for both sides**: ingesting the corpus and embedding the query.
- **Test on the dev host first**, then promote to the production droplet after San
  has used it.
- A blog post that quotes a Heavenletter is not registered as a witness, and there
  is no "discussed in the blog" link on letter pages.

## Part A: OpenAI embedding backend

### Measured, on the real corpus

| | |
|---|---|
| Corpus | 6,620 letters, ~5.4 M tokens |
| Throughput | 56,704 tokens in 5.7 s on one request (~10 K tok/s) |
| Whole-corpus embed | about 5 minutes in batches |
| Cost, `3-large` | $0.70 one time at $0.13/M |
| Cost, `3-small` | $0.11 one time |
| Query cost | ~$0.000002 per question |
| Vectors at 1,024 dims | 27 MB |

Model: **`text-embedding-3-large` with `dimensions=1024`**. The model accepts a
shortened vector and at 1,024 dims keeps retrieval quality close to `3-small` at its
full 1,536, for two thirds of the storage. Same model and dims for ingestion and
query. The model name and dimension must be configurable, because re-embedding
6,620 letters costs cents and takes minutes.

Unlike all-MiniLM (256-token window), OpenAI's limit is 8,191 tokens per input and
Heavenletters average ~811, so **no truncation and no quote-stripping is required**
for the letters.

### Work

1. `OpenAIEmbedder(Embedder)` in `src/embedder.py`:
   - `dim` from `OPENAI_EMBED_DIM` (default 1024), model from `OPENAI_EMBED_MODEL`
     (default `text-embedding-3-large`), key from `OPENAI_API_KEY`.
   - Calls `POST https://api.openai.com/v1/embeddings` with `input` as a list,
     `dimensions` when the model accepts it. L2-normalise, float32.
   - Batches by token estimate, not by count alone: keep each request under the
     per-request limit (2048 inputs, 300 K tokens), retry on 429 with backoff,
     fail loudly on 401/403 (bad key or no credit) instead of silently degrading.
   - `available` property: key present. A live probe is separate (see health).
2. Register the backend: `get_embedder("openai")`, `get_dim("openai")`, and a new
   `EMBEDDING_BACKEND=openai` value. `auto` is currently "vertex then local"; make
   the primary selectable so `openai` can be primary with no fallback, and document
   that `auto` still means Vertex.
3. **Vector store selection.** `src/main.py` hardcodes `_vertex_store` and
   `_local_store`, both `dim=768`. Replace the pair with a backend-to-store mapping
   driven by `EMBEDDING_BACKEND` (suffix `openai` → `data/embeddings_openai.npy`,
   dim from the embedder) and keep the existing suffixes working. `DocStore` already
   detects the dimension from the file; the mismatch to avoid is an embedder of one
   dimension querying a store of another. On start, refuse to serve semantic search
   when `embedder.dim != store.dim`, and say so in `/health`.
4. **Embed from the existing database.** New `scripts/embed_openai_from_db.py`,
   modelled on `scripts/embed_local_from_db.py`: reads `documents` in rowid order,
   writes `embeddings_openai.npy` so vector row `i` is doc id `i+1`, resumable with
   checkpoints, atomic save, and an alignment check (row count must equal document
   count before it declares success). Re-ingesting the corpus is not needed and
   would risk the "INSERT OR IGNORE still appends a vector" trap in `src/ingest.py`.
5. **`/health` tells the truth.** Report `backend`, `model`, `dim`, `documents`,
   `vectors_rows` for the active store, and `dim_match`. Add `?probe=1` which does
   one tiny embedding call and reports `embed_ok` plus latency. The current
   `vertex_ready` field must stop answering a different question than its name.
6. **Error behaviour.** When the embedder is unavailable, `/search` with
   `mode=semantic|hybrid` returns a clear 503 with a reason, and the UI shows it,
   instead of a generic 500 or a silent empty result. `mode=keyword` keeps working.

### Acceptance

- `python -m src.ingest --backend openai` embeds a 3-document fixture; the vectors
  land in `embeddings_openai.npy` with the right dim and row alignment.
- `scripts/embed_openai_from_db.py` completes all 6,620 rows in under 15 minutes,
  reports tokens and estimated cost, and resumes correctly when interrupted.
- `/search?q=creating community&mode=semantic` and `mode=hybrid` return answers, and
  the top hits are sane for three known queries: `when I started volunteering`,
  `Godwrite with ease`, `divine love`.
- Keyword mode is unchanged.
- `GET /health?probe=1` reports true embedder state; with a deliberately bad key it
  reports `embed_ok: false` and semantic search returns 503 with a reason.
- Cost is logged per run (tokens and dollars), so the spend is visible.

## Part B: privileged access

### What exists today

- One shared admin login (`HEAVEN_ADMIN_USER` / bcrypt hash file), issuing a JWT
  valid 24 h, stored in `localStorage` by the web UI.
- One static API key (`HEAVEN_API_KEY`) accepted as a bearer on every endpoint,
  including `/analyze` which costs money. `dev-key` is the value the Makefile and
  the tests use.
- `/search`, `/documents/{id}`, `/stats`, `/analyze`, `/share` (create) require a
  bearer. `/` serves the UI shell, `/health` answers openly, and `/share/{slug}`
  is public by design.
- Giving a second person access today means handing over the one admin password.
  There is no per-person account, no revocation, no role, and no rate limit.

### Work

1. **Per-person accounts in a file.** `USERS_FILE` (default `/run/secrets/users.json`),
   mounted read-only, a list of `{username, password_hash, role, active, note}`.
   Roles: `admin` (everything, including `/analyze` and share creation) and
   `member` (search, read, analyze within the rate limit). A helper
   `scripts/hash_password.py` already exists for bcrypt hashes; extend it to add or
   update a user entry.
2. **Retire the shared admin and the static key in production.** The `users` file
   replaces `HEAVEN_ADMIN_USER` / password hash. `HEAVEN_API_KEY` is only honoured
   when `ALLOW_STATIC_API_KEY=1` (for scripts and tests), and the server logs a
   warning at startup when it is on. `dev-key` must never be accepted in a
   deployment. `Makefile` dev target keeps working via `ALLOW_STATIC_API_KEY=1`.
3. **Refresh tokens.** Keep the 24 h JWT. Add `POST /auth/refresh` (auth required)
   so a working session is not cut off mid-use. No server-side session store: a
   revoked user is stopped at the next token expiry (24 h), and the UI login must
   not cache a token that fails.
4. **Startup guards, fail loud:**
   - refuse to start when `HEAVEN_JWT_SECRET` is empty, shorter than 24 characters,
     or the placeholder from `.env.example`;
   - refuse to start when the users file is missing, unreadable, empty, or holds no
     active user;
   - warn when `CORS_ORIGINS=*` in a deployment.
5. **The route matrix is the contract.** Every data route requires a valid bearer.
   `/` (shell only, no data), `/health` (counts and states, no secrets) and
   `/share/{slug}` stay open. Add `SHARE_PUBLIC=0` to make share links require
   auth, and state the setting on the share response so it is never a surprise.
6. **Rate limits to protect the credits.** In-process, per user: `/analyze` 10 per
   hour, `/search` 120 per minute, 429 with `Retry-After`. One process, one dict,
   documented as resetting on restart.
7. **Tests.** Extend `scripts/test_e2e.py` with an auth matrix: no token → 401 on
   `/search`, `/documents/1`, `/stats`, `/analyze`, `/share`; bad token → 401; expired
   token → 401; member token → 200 on search and 403 where admin is required; wrong
   password → 401; static key with `ALLOW_STATIC_API_KEY` off → 401; the server
   refuses to boot with a default secret. Test with the real HTTP layer, not by
   importing the function.

### Acceptance

- Two accounts exist, one `admin` and one `member`, each with its own password.
- A request without a token gets 401 on every data route; the UI shows a login
  screen and nothing else until it has a token.
- `/analyze` over its limit returns 429.
- `docker compose config` plus a boot with the placeholder secret fails with a
  message that says which variable is wrong.
- The auth matrix passes in `make test`.

## Part C: run the whole app for testing, then promote

### Test deployment

- Build and run the container by the same compose file that production uses; the
  difference is configuration only (`.env`, the data directory, the users file),
  never a code path.
- Move the existing corpus across read-only: the SQLite database with the 6,620
  documents is copied out of production, checksummed, and compared on row count
  before it is used. It is a copy; production keeps serving.
- The dev host already runs two unrelated stacks (a Drupal site on :80 and the
  mail archive on :3400). Pick a free port, keep the container's network local
  unless a reverse proxy needs it, and note both in the deploy runbook.
- Mount trap: bind-mounting a secrets file that does not exist creates a
  *directory* at that path and the container then fails to read it. Create the
  file before `up`, and check it is a file in the runbook.
- The compose file names an external docker network. On a host that does not have
  it, `up` fails. Create it or override the network in a local compose file.

### Acceptance for the test phase

- San opens the app from another machine on the LAN, logs in with his own account,
  and can run semantic, hybrid and keyword searches and one `/analyze`.
- `GET /health?probe=1` shows the OpenAI backend, dimension 1024, 6,620 vectors,
  alignment ok, probe ok.
- Two accounts behave as the matrix says.
- A reboot of the host brings the container back and the app still answers.

### Promotion to production (after San has tested)

1. Take a copy of production's `data/` (docs.db, the two old vector files, shared/).
2. Ship the same image/commit that was tested; do not rebuild from a different tree.
3. Copy `embeddings_openai.npy` across rather than re-embedding on the droplet; the
   droplet's memory is small.
4. Swap the `.env` and users file, restart, check `/health?probe=1`.
5. Rollback is the previous image with the previous `data/`: keep both until San
   accepts the new one.

## Out of scope

- Changing the corpus or adding documents to it. The 6,620 letters are the corpus.
- Re-embedding with a second provider or keeping two live vector spaces. The old
  `.npy` files stay on disk until the new one is accepted, then their removal is a
  separate decision.
- Public self-service signup, password reset by email, OAuth.
- A public share gallery. Existing `/share/{slug}` pages keep working; whether
  they stay open is a separate call.

## Part D: the d5 corpus re-export (added 2026-12-14)

The 6,620-letter corpus was stale. The d5 site has moved on: new formatting and
fixes. The corpus is rebuilt from the d5 database, not topped up.

`scripts/export_d5_corpus.py` reads the published English letters from the
Drupal 5 database and writes ingest batches plus a manifest. Verified against
the running d5 database on 2026-12-14:

| | |
|---|---|
| Letters | 6,620 published English (6,628 exist, 8 unpublished) |
| Schema | `localizernode.language = 'eng'` (the older exporter uses `locale`) |
| Changed vs the old corpus (after whitespace normalisation) | 649 of 6,619 (5,970 identical) |
| Titles changed | 18 |
| Metadata changed (publish number / date / permalink) | 64 |
| One letter replaced | publish #3585 is now nid 21486, was 21093 |
| Source warning | nid 6526 has a raw `<?php` fragment in its body |

The "changes" are largely formatting: 470 bodies now carry inline HTML (links,
`em`, `strong`, `span`, `cite`, `blockquote`), and the old corpus never had any.
The exporter strips tags to the text a reader sees and keeps the link targets in
`metadata.links`. It also decodes entities (`Poof&#33;` becomes `Poof!`) and
normalises line endings to LF. A small number are real text edits (a sentence
removed in #9392, a double space fixed in #8913).

Because the corpus changes shape, it is a **rebuild into a fresh data directory**
(the old `docs.db` is not appended to), so the removed nid disappears and the
replacement gets a clean row.

Acceptance: the export manifest's count is 6,620, the corpus checksum is stable
across two runs, every batch ingests, and `embeddings_openai.npy` has one row
per document in the same order.
