"""FastAPI server exposing the Heavenletters search engine as a REST API.

Endpoints:
    POST /auth/login         — get JWT token
    GET  /search             — semantic/hybrid search (auto-failover)
    GET  /documents/{id}     — retrieve document
    GET  /stats              — database stats
    POST /analyze            — search + LLM analysis (requires DEEPSEEK_API_KEY)
"""

from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dotenv import load_dotenv

load_dotenv()  # Load .env for bare-uvicorn runs (Docker/compose env already set)

from .auth import (
    LoginRequest, TokenResponse, User, analyze_limiter, create_access_token,
    current_user, enforce, login, require_admin, require_auth, search_limiter,
    validate_auth_config,
)
from .embedder import (
    AutoEmbedder, BGEBaseEmbedder, MiniLMEmbedder, OpenAIEmbedder, get_embedder,
    get_dim,
)
from .search import (
    extract_phrases,
    hybrid_search,
    keyword_search,
    phrase_filter_ids,
    semantic_search,
)
from .store import DEFAULT_EMBEDDING_DIM, DocStore

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
ANALYZE_MODEL = os.environ.get("ANALYZE_MODEL", "deepseek-v4-flash")
ANALYZE_SYSTEM_PROMPT = os.environ.get(
    "ANALYZE_SYSTEM_PROMPT",
    (
        "You are a research assistant analyzing a collection of Heavenletters — "
        "spiritual channeled messages that explore themes of divine love, unity, "
        "consciousness, and the human experience. "
        "You answer questions based on the documents provided. "
        "Be thorough, nuanced, and quote relevant passages. "
        "If the documents don't address the question, say so honestly."
    ),
)

# Stores by vector suffix. Each backend has its own .npy over the same docs.db.
_stores: dict[str, DocStore] = {}
_embedder = None

BACKEND_SUFFIX = {"vertex": "vertex", "openai": "openai", "local": "local", "minilm": "local"}


def get_store(suffix: str) -> DocStore:
    if suffix not in _stores:
        _stores[suffix] = DocStore("data", dim=DEFAULT_EMBEDDING_DIM, vec_suffix=suffix)
    return _stores[suffix]


def get_vertex_store() -> DocStore:
    return get_store("vertex")


def get_local_store() -> DocStore:
    return get_store("local")


def get_openai_store() -> DocStore:
    return get_store("openai")


def active_backend_name() -> str:
    """The backend the configured embedder is expected to be, by type."""
    embedder = get_embedder_instance()
    if isinstance(embedder, OpenAIEmbedder):
        return "openai"
    if isinstance(embedder, BGEBaseEmbedder):
        return "local"
    if isinstance(embedder, MiniLMEmbedder):
        return "minilm"
    if isinstance(embedder, AutoEmbedder):
        return "vertex" if embedder.primary_healthy else "local"
    return "vertex"


def get_embedder_instance():
    global _embedder
    if _embedder is None:
        explicit = os.environ.get("EMBEDDING_BACKEND", "")
        # Explicit choice wins. `openai` is a full backend: no silent fallback to
        # a different model, because vectors from two models cannot be compared.
        if explicit in ("vertex", "local", "minilm", "openai"):
            _embedder = get_embedder(explicit)
        # No explicit setting: use whichever vector store is populated.
        elif get_openai_store().has_vectors:
            _embedder = get_embedder("openai")
        elif get_vertex_store().has_vectors and get_vertex_store().dim == 768:
            _embedder = get_embedder("auto")
        elif get_local_store().has_vectors and get_local_store().dim == 384:
            _embedder = get_embedder("minilm")
        else:
            _embedder = get_embedder()
    return _embedder


@asynccontextmanager
async def lifespan(app: FastAPI):
    warnings = validate_auth_config()
    for w in warnings:
        print(f"[auth] WARNING: {w}")
    for suffix in ("vertex", "local", "openai"):
        try:
            get_store(suffix)
        except Exception as e:
            print(f"[store] {suffix} not loaded: {e}")
    get_embedder_instance()
    yield
    for s in _stores.values():
        s.close()


app = FastAPI(
    title="Heavenletters Search API",
    description="Semantic search over the Heavenletters corpus",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Static UI ──────────────────────────────────────────────────────

UI_DIR = os.path.join(os.path.dirname(__file__), "ui")

if os.path.isdir(UI_DIR):
    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")

    @app.get("/")
    async def serve_ui():
        return FileResponse(os.path.join(UI_DIR, "index.html"))


# ── Models ──────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    id: int
    external_id: Optional[str] = None
    title: Optional[str] = None
    content: str
    metadata: dict = {}
    score: float
    source: str  # "semantic", "keyword", or "hybrid"
    permalink: Optional[str] = None
    publish_number: Optional[int] = None
    published_date: Optional[str] = None
    excerpt: Optional[str] = None
    # "exact" for a full match, "fragment" for a cascade near-match
    match_type: Optional[str] = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    total_docs: int
    results: list[SearchResult]
    embedding_backend: str = "unknown"
    # Double-quoted phrases in the query; non-empty means results are
    # restricted to letters containing every phrase (issues #10, #11)
    phrases: list[str] = []


class AnalyzeRequest(BaseModel):
    query: str
    instructions: str = "Analyze the following documents and answer the user's question."
    top_k: int = 5
    model: str = ANALYZE_MODEL


class AnalyzeResponse(BaseModel):
    query: str
    model: str                      # the model the API reports it used
    requested_model: Optional[str] = None  # the name we asked for (may be an alias)
    api: str = ""                   # the API that answered, e.g. "DeepSeek API (api.deepseek.com)"
    documents_retrieved: int
    tokens_used: Optional[int] = None
    analysis: str
    sources: list[dict] = []


def analyze_api_label() -> str:
    """A short human label for the chat-completions API that answers /analyze."""
    host = urlparse(DEEPSEEK_BASE_URL).netloc or DEEPSEEK_BASE_URL
    name = "DeepSeek API" if "deepseek" in host else "Chat Completions API"
    return f"{name} ({host})"


# ── Routes ──────────────────────────────────────────────────────────

def get_search_store(embedder) -> DocStore | None:
    """Choose the corpus vector store whose vectors were embedded by the same
    model as the query embedder. Cross-model cosine similarity is meaningless,
    so bge-base queries must search bge-base corpus vectors, OpenAI queries
    search OpenAI corpus vectors, etc.

    Returns None when no store matches the embedder's model and dimension: the
    caller must answer 503, not search an unrelated vector space.
    """
    if isinstance(embedder, OpenAIEmbedder):
        store = get_openai_store()
        store.refresh_if_changed()
        return store if store.has_vectors and store.dim == embedder.dim else None

    local_store = get_local_store()
    local_store.refresh_if_changed()
    if isinstance(embedder, (BGEBaseEmbedder, MiniLMEmbedder)):
        return local_store if local_store.has_vectors and local_store.dim == embedder.dim else None

    vertex_store = get_vertex_store()
    vertex_store.refresh_if_changed()
    if isinstance(embedder, AutoEmbedder):
        if embedder.primary_healthy and vertex_store.has_vectors and vertex_store.dim == embedder.dim:
            return vertex_store
        return local_store if local_store.has_vectors and local_store.dim == embedder.dim else None

    if vertex_store.has_vectors and vertex_store.dim == embedder.dim:
        return vertex_store
    if local_store.has_vectors and local_store.dim == embedder.dim:
        return local_store
    return None


def semantic_unavailable_reason(embedder) -> str | None:
    """Why semantic search cannot answer right now, or None when it can."""
    if isinstance(embedder, OpenAIEmbedder) and not embedder.available:
        return "OpenAI embedder has no OPENAI_API_KEY configured"
    if isinstance(embedder, AutoEmbedder) and not embedder.primary_healthy:
        # the fallback may still answer if local vectors exist
        store = get_search_store(embedder)
        if store is None:
            return "primary embedder failed and no local fallback vectors are installed"
    if get_search_store(embedder) is None:
        return (f"no vector store matches the {active_backend_name()} embedder "
                f"(dim {embedder.dim}); run the embedding script first")
    return None


@app.post("/auth/login", response_model=TokenResponse)
def auth_login(req: LoginRequest):
    return login(req)


@app.post("/auth/refresh", response_model=TokenResponse)
def auth_refresh(user: User = Depends(current_user)):
    """Issue a fresh token for a still-valid one."""
    return TokenResponse(access_token=create_access_token(user.username, user.role))


@app.get("/search", response_model=SearchResponse)
def api_search(
    q: str = Query(..., description="Search query"),
    mode: str = Query("hybrid", pattern="^(hybrid|semantic|keyword)$"),
    top: int = Query(10, ge=1, le=100),
    user: User = Depends(current_user),
):
    enforce(search_limiter, user)
    embedder = get_embedder_instance()
    store = get_search_store(embedder)
    local_store = get_local_store()
    total = (store or get_vertex_store()).count()

    phrases = extract_phrases(q)

    if mode != "keyword":
        reason = semantic_unavailable_reason(embedder)
        if reason:
            raise HTTPException(status_code=503, detail=f"Semantic search unavailable: {reason}")

    try:
        if mode == "semantic":
            # Quoted phrases are a hard filter here too (issue #10).
            allowed = phrase_filter_ids(store, q)
            if allowed is not None and not allowed:
                results = []
            else:
                results = semantic_search(
                    store, q, top_k=top,
                    embedder=embedder, fallback_store=local_store,
                    allowed_ids=allowed,
                )
        elif mode == "keyword":
            results = keyword_search(store or get_vertex_store(), q, top_k=top)
        else:
            results = hybrid_search(
                store, q, top_k=top,
                embedder=embedder, fallback_store=local_store,
            )
    except RuntimeError as e:
        # the embedder answered with an error (bad key, no credit, network)
        raise HTTPException(status_code=503, detail=f"Embedding failed: {e}")

    # Detect which backend was actually used
    if isinstance(embedder, AutoEmbedder):
        backend_used = "vertex" if embedder.primary_healthy else "local"
    else:
        backend_used = active_backend_name()

    return SearchResponse(
        query=q,
        mode=mode,
        total_docs=total,
        results=[SearchResponse._scrub(r) for r in results],
        embedding_backend=backend_used,
        phrases=phrases,
    )


@app.get("/documents/{doc_id}")
def api_get_document(
    doc_id: int,
    _user: User = Depends(current_user),
):
    store = get_search_store(get_embedder_instance()) or get_vertex_store()
    doc = store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@app.get("/stats")
def api_stats(_user: User = Depends(current_user)):
    def _vec_info(store: DocStore) -> dict:
        try:
            store.refresh_if_changed()
            if store.has_vectors:
                path = store.vec_path if store.vec_path.exists() else store._legacy_path
                size_mb = round(path.stat().st_size / (1024 * 1024), 2)
                return {"has_vectors": True, "dim": store.dim, "size_mb": size_mb}
        except (FileNotFoundError, OSError):
            pass
        return {"has_vectors": False, "dim": store.dim, "size_mb": 0}

    store = get_vertex_store()
    return {
        "total_documents": store.count(),
        "db_size_mb": (
            round(store.db_path.stat().st_size / (1024 * 1024), 2)
            if store.db_path.exists() else 0
        ),
        "active_backend": active_backend_name(),
        "vertex": _vec_info(get_vertex_store()),
        "local": _vec_info(get_local_store()),
        "openai": _vec_info(get_openai_store()),
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def api_analyze(
    req: AnalyzeRequest,
    user: User = Depends(current_user),
):
    enforce(analyze_limiter, user)
    if not DEEPSEEK_API_KEY:
        raise HTTPException(status_code=500, detail="DEEPSEEK_API_KEY not configured")

    local_store = get_local_store()
    embedder = get_embedder_instance()
    reason = semantic_unavailable_reason(embedder)
    if reason:
        raise HTTPException(status_code=503, detail=f"Semantic search unavailable: {reason}")
    primary_store = get_search_store(embedder)

    try:
        results = hybrid_search(
            primary_store, req.query, top_k=req.top_k,
            embedder=embedder, fallback_store=local_store,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Embedding failed: {e}")

    if not results:
        return AnalyzeResponse(
            query=req.query,
            model=req.model,
            requested_model=req.model,
            api=analyze_api_label(),
            documents_retrieved=0,
            analysis="No relevant documents found.",
        )

    context_parts = []
    sources = []
    for i, doc in enumerate(results, 1):
        pub_num = doc.get("metadata", {}).get("publish_number", "Unknown")
        title = doc.get("title") or f"Heavenletter"
        permalink = doc.get("metadata", {}).get("permalink", "")
        sources.append({
            "publish_number": pub_num,
            "title": title,
            "permalink": permalink,
        })
        label = f"Heavenletter #{pub_num}: {title}"
        context_parts.append(f"--- {label} ---\n{doc['content']}\n")

    context = "\n".join(context_parts)

    system_prompt = ANALYZE_SYSTEM_PROMPT

    user_message = f"{req.instructions}\n\nUser question: {req.query}\n\nRelevant documents:\n\n{context}"

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{DEEPSEEK_BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": req.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.3,
                "max_tokens": 4000,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    choice = data["choices"][0]
    usage = data.get("usage", {})
    # Report what the API says it ran, not just the name we sent: an alias
    # like deepseek-v4-flash resolves to deepseek-flash.
    resolved_model = data.get("model") or req.model

    return AnalyzeResponse(
        query=req.query,
        model=resolved_model,
        requested_model=req.model,
        api=analyze_api_label(),
        documents_retrieved=len(results),
        tokens_used=usage.get("total_tokens"),
        analysis=choice["message"]["content"],
        sources=sources,
    )


# ── Share / Permalink ─────────────────────────────────────────────

import hashlib
import secrets

SHARED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "shared")
SAVED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "saved")
os.makedirs(SHARED_DIR, exist_ok=True)
os.makedirs(SAVED_DIR, exist_ok=True)


class ShareRequest(BaseModel):
    query: str
    mode: str = "hybrid"
    results: list[dict] = []
    analysis: str = ""
    sources: list[dict] = []
    backend: str = ""
    model: str = ""
    requested_model: str = ""
    api: str = ""


class ShareResponse(BaseModel):
    url: str
    slug: str


def public_base_url() -> str:
    """Base URL for links handed out by the API, e.g. https://search.example.org.

    Empty by default, in which case share URLs are relative and the browser
    resolves them against its own origin (which carries the scheme, so an
    HTTPS deployment gets https URLs with no configuration). Set it when a
    non-browser caller needs an absolute URL, or when the public origin differs
    from the one the app is reached on.
    """
    return os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")


@app.post("/share", response_model=ShareResponse)
def api_share(req: ShareRequest, _user: User = Depends(require_admin)):
    """Save search + analysis as a shareable permalink (admins only)."""
    # 128 bits: the slug is the capability for a public share link, so it must
    # not be guessable (the old 8-char slug was 32 bits).
    slug = secrets.token_hex(16)

    # Build a self-contained HTML page
    results_html = _build_results_html(req.results, req.backend, req.query)
    analysis_html = _build_analysis_html(req.analysis, req.sources, req.model,
                                         req.requested_model, req.api)

    page = SHARE_TEMPLATE.format(
        query=req.query,
        mode=req.mode,
        backend=req.backend,
        results_html=results_html,
        analysis_html=analysis_html,
        slug=slug,
    )

    path = os.path.join(SHARED_DIR, f"{slug}.html")
    with open(path, "w") as f:
        f.write(page)

    # Sidecar record: what was saved, when, and with which model. This is what
    # the Saved list and the Markdown download read.
    import json as _json
    from datetime import datetime as _dt, timezone as _tz
    record = {
        "slug": slug,
        "created_at": _dt.now(_tz.utc).isoformat(timespec="seconds"),
        "query": req.query,
        "mode": req.mode,
        "backend": req.backend,
        "model": req.model,
        "requested_model": req.requested_model,
        "api": req.api,
        "analysis": req.analysis,
        "sources": req.sources,
        "results": req.results,
    }
    with open(os.path.join(SAVED_DIR, f"{slug}.json"), "w", encoding="utf-8") as f:
        _json.dump(record, f, ensure_ascii=False, indent=1)

    base = public_base_url()
    url = f"{base}/share/{slug}" if base else f"/share/{slug}"
    return ShareResponse(url=url, slug=slug)


@app.get("/saved")
def api_saved(_user: User = Depends(current_user)):
    """List saved searches/analyses, newest first (bearer required)."""
    import json as _json
    items = []
    try:
        names = sorted(os.listdir(SAVED_DIR), reverse=True)
    except FileNotFoundError:
        names = []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(SAVED_DIR, name), encoding="utf-8") as f:
                rec = _json.load(f)
        except Exception:
            continue
        items.append({
            "slug": rec.get("slug"),
            "url": f"/share/{rec.get('slug')}",
            "query": rec.get("query", ""),
            "created_at": rec.get("created_at", ""),
            "model": rec.get("model", ""),
            "mode": rec.get("mode", ""),
            "has_analysis": bool(rec.get("analysis")),
            "sources": len(rec.get("sources") or []),
        })
    items.sort(key=lambda r: r.get("created_at") or "", reverse=True)
    return {"saved": items}


@app.get("/share/{slug}")
def api_get_share(request: Request, slug: str, format: str = "html"):
    """Serve a previously saved permalink, as HTML or as Markdown.

    Public when SHARE_PUBLIC is not "0". With SHARE_PUBLIC=0 a bearer token is
    required, so a test deployment can keep its saved pages private.
    `?format=md` returns the saved analysis as a Markdown file for download.
    """
    if os.environ.get("SHARE_PUBLIC", "1") == "0":
        auth = request.headers.get("authorization", "") if request else ""
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        from .auth import API_KEY, ALLOW_STATIC_KEY, verify_token
        ok = bool(token) and ((ALLOW_STATIC_KEY and API_KEY and token == API_KEY) or verify_token(token))
        if not ok:
            raise HTTPException(status_code=401, detail="Authentication required for saved pages")
    # Sanitize slug to prevent path traversal
    safe = ''.join(c for c in slug if c.isalnum())
    if safe != slug:
        raise HTTPException(status_code=404, detail="Not found")
    if format == "md":
        import json as _json
        rec_path = os.path.join(SAVED_DIR, f"{safe}.json")
        if not os.path.isfile(rec_path):
            raise HTTPException(status_code=404, detail="Not found")
        with open(rec_path, encoding="utf-8") as f:
            rec = _json.load(f)
        md = _saved_markdown(rec)
        filename = _slugify(rec.get("query", "heavenletter")) + ".md"
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    path = os.path.join(SHARED_DIR, f"{safe}.html")
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(path)


def _slugify(text: str, limit: int = 60) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (s[:limit].rstrip("-") or "heavenletter")


def _saved_markdown(rec: dict) -> str:
    """The saved search/analysis as a standalone Markdown document."""
    lines = ["---",
             f"query: {json_dumps_plain(rec.get('query', ''))}",
             f"saved_at: {rec.get('created_at', '')}",
             f"mode: {rec.get('mode', '')}"]
    if rec.get("model"):
        lines.append(f"model: {rec['model']}")
    if rec.get("requested_model") and rec.get("requested_model") != rec.get("model"):
        lines.append(f"requested_model: {rec['requested_model']}")
    if rec.get("api"):
        lines.append(f"api: {rec['api']}")
    lines += ["---", "", f"# {rec.get('query', 'Heavenletters search')}", ""]

    if rec.get("analysis"):
        via = rec.get("model", "")
        if rec.get("api"):
            via = f"{via} · {rec['api']}" if via else rec["api"]
        if via:
            lines += [f"_Analysis via {via}_", ""]
        lines += [rec["analysis"].strip(), ""]

    sources = rec.get("sources") or []
    if sources:
        lines.append("## Sources")
        lines.append("")
        for s in sources:
            num = s.get("publish_number", "")
            title = s.get("title", "")
            link = f"https://heavenletters.org/{s['permalink']}" if s.get("permalink") else ""
            lines.append(f"- Heavenletter #{num}: {title}" + (f" — {link}" if link else ""))
        lines.append("")

    results = rec.get("results") or []
    if results:
        lines.append("## Results")
        lines.append("")
        for r in results:
            meta = r.get("metadata") or {}
            num = meta.get("publish_number", "")
            title = r.get("title", "Heavenletter")
            link = f"https://heavenletters.org/{meta['permalink']}" if meta.get("permalink") else ""
            lines.append(f"- #{num} {title}" + (f" — {link}" if link else ""))
        lines.append("")
    return "\n".join(lines)


def json_dumps_plain(value) -> str:
    """A YAML-safe double-quoted scalar."""
    import json as _json
    return _json.dumps(str(value), ensure_ascii=False)


@app.get("/health")
def health(probe: int = 0):
    """Report the state of the active embedder and its vector store.

    `probe=1` makes one small embedding call and reports whether it answered, so
    "ready" means the embedder actually works, not that a file exists.
    """
    embedder = get_embedder_instance()
    backend = active_backend_name()
    store = get_search_store(embedder)
    doc_store = store or get_vertex_store()
    out = {
        "status": "ok",
        "documents": doc_store.count(),
        "backend": backend,
        "model": getattr(embedder, "model", None),
        "embedder_dim": embedder.dim,
        "store": store.vec_path.name if store else None,
        "vectors_rows": int(store.vectors.shape[0]) if store and store.has_vectors else 0,
        "dim_match": bool(store and store.dim == embedder.dim),
        "embedder_available": bool(getattr(embedder, "available", True)),
    }
    if probe:
        import time as _time
        t0 = _time.time()
        try:
            vec = embedder.embed_query("health probe")
            out["probe"] = {"embed_ok": True, "dim": int(vec.shape[0]),
                            "ms": round((_time.time() - t0) * 1000, 1)}
        except Exception as e:
            # /health is unauthenticated: report the reason, not the upstream
            # body, which can echo a masked key or account details.
            reason = str(e).split(": {")[0].split("You can find")[0].strip()[:160]
            out["probe"] = {"embed_ok": False, "error": reason,
                            "ms": round((_time.time() - t0) * 1000, 1)}
    return out


# ── Share template & helpers ───────────────────────────────────────

def _html_escape(s):
    """Basic HTML entity escaping."""
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _highlight_phrases(escaped_text: str, phrases: list[str]) -> str:
    """Wrap the first occurrence of each quoted phrase in <mark>.

    Works on already-HTML-escaped text, so the pattern is built from the
    escaped words. Whitespace in the phrase matches any whitespace run.
    """
    for phrase in phrases:
        words = [re.escape(_html_escape(w)) for w in phrase.split()]
        if not words:
            continue
        pattern = re.compile(r"\s+".join(words), re.IGNORECASE)
        escaped_text, _ = pattern.subn(
            lambda m: f"<mark>{m.group(0)}</mark>", escaped_text, count=1
        )
    return escaped_text


def _build_results_html(results: list[dict], backend: str, query: str = "") -> str:
    if not results:
        return '<div class="status">No results</div>'
    phrases = extract_phrases(query)
    parts = []
    for r in results:
        title = _html_escape(r.get("title", "Heavenletter"))
        excerpt = _highlight_phrases(_html_escape(r.get("excerpt", "")), phrases)
        score = r.get("_score", r.get("score", 0))
        source = _html_escape(r.get("_source", ""))
        if r.get("match_type") == "fragment":
            source += " · near match"
        meta = r.get("metadata", {})
        pub_num = meta.get("publish_number", "")
        permalink = meta.get("permalink", "")
        url = f"https://heavenletters.org/{permalink}" if permalink else "#"

        parts.append(f'''<div class="result">
  <div class="result-header">
    <span class="result-title"><a href="{_html_escape(url)}" target="_blank">{title}</a></span>
    <span class="result-number">#{_html_escape(str(pub_num))}</span>
  </div>
  <div class="result-excerpt">{excerpt}</div>
  <div class="result-meta">
    <span>{source}</span>
    <span>score: {score:.4f}</span>
    <span>{_html_escape(backend)}</span>
  </div>
</div>''')
    return "\n".join(parts)


def _build_analysis_html(analysis: str, sources: list[dict], model: str = "",
                         requested_model: str = "", api: str = "") -> str:
    """Build analysis section with sources as HTML, raw markdown for JS rendering."""
    if not analysis:
        return ""
    parts = ['<div id="analyze-result">', '<h3>Analysis</h3>']
    if model:
        via = (f'<div class="analyze-via">Analysis via <strong>{_html_escape(model)}</strong>'
               + (f' · {_html_escape(api)}' if api else '')
               + (f' <span class="muted">(requested {_html_escape(requested_model)})</span>'
                  if requested_model and requested_model != model else '')
               + '</div>')
        parts.append(via)
    if sources:
        src_links = []
        for s in sources:
            num = _html_escape(str(s.get("publish_number", "")))
            title = _html_escape(s.get("title", ""))
            permalink = s.get("permalink", "")
            url = f"https://heavenletters.org/{permalink}" if permalink else "#"
            src_links.append(
                f'<span class="source-item"><a href="{_html_escape(url)}" target="_blank">'
                f'Heavenletter #{num}: {title}</a></span>'
            )
        parts.append('<div class="source-list">Based on: ' + ", ".join(src_links) + "</div>")
    # Embed raw markdown for client-side rendering with marked.js
    escaped_analysis = analysis.replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${")
    parts.append(f'<div id="analysis-content"></div>')
    parts.append(f'<script type="text/markdown" id="analysis-raw">{escaped_analysis}</script>')
    parts.append('</div>')
    return "\n".join(parts)


SHARE_TEMPLATE = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Heavenletters: {query}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=Lexend:wght@300;400;500;600&display=swap" rel="stylesheet">
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --cream: #f9f0d9; --white: #ffffff; --charcoal: #403f3e;
    --ab-standard: #2e82f5; --ab-light: #d8e8fd; --ab-dark: #084eaf;
    --mb-standard: #ED2960; --mb-light: #f8b4c7; --mb-dark: #bb1141;
    --bl-standard: #FDE80F; --bl-light: #fef9c2; --beige: #b7b2a3;
  }}
  body {{
    font-family: 'Lexend', sans-serif;
    background-color: var(--cream); color: var(--charcoal);
    font-size: 1.125rem; line-height: 1.75; min-height: 100vh;
    display: flex; flex-direction: column; align-items: center;
  }}
  h1, h2, h3, h4 {{ font-family: 'EB Garamond', serif; }}
  header {{
    width: 100%; padding: 3rem 1.5rem 0; text-align: center;
  }}
  header h1 {{
    font-size: 2.4rem; font-weight: 600; letter-spacing: 0.02em; color: var(--mb-standard);
  }}
  header p {{ font-size: 1.05rem; color: var(--charcoal); opacity: 0.7; margin-top: 0.35rem; }}
  main {{
    width: 100%; max-width: 760px; padding: 2rem 1.5rem 4rem;
  }}
  .query-display {{
    background: var(--white); border: 1px solid var(--beige);
    border-radius: 0.6rem; padding: 1.5rem 1.75rem; margin-bottom: 2rem;
  }}
  .query-display .q {{ font-family: 'EB Garamond', serif; font-size: 1.5rem; color: var(--charcoal); font-weight: 600; }}
  .query-display .meta {{ font-size: 0.95rem; color: var(--beige); margin-top: 0.5rem; }}
  .result {{
    background: var(--white); border: 1px solid var(--beige);
    border-radius: 0.6rem; padding: 1.5rem 1.75rem; margin-bottom: 1rem;
    transition: box-shadow 0.15s;
  }}
  .result:hover {{ box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  .result-header {{
    display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: 0.6rem; gap: 1rem;
  }}
  .result-title {{ font-family: 'EB Garamond', serif; font-size: 1.25rem; font-weight: 600; }}
  .result-title a {{ color: var(--charcoal); text-decoration: none; }}
  .result-title a:hover {{ color: var(--mb-standard); }}
  .result-number {{ font-size: 0.9rem; color: var(--beige); white-space: nowrap; }}
  .result-excerpt {{ font-size: 1rem; line-height: 1.7; color: var(--charcoal); opacity: 0.85; }}
  .result-meta {{
    display: flex; gap: 1rem; margin-top: 0.75rem;
    font-size: 0.8rem; color: var(--beige);
  }}
  .result-meta span {{
    background: var(--cream); padding: 0.15rem 0.5rem; border-radius: 0.3rem;
  }}
  #analyze-result {{
    margin-top: 3rem; background: var(--white);
    border: 1px solid var(--beige); border-left: 4px solid var(--mb-standard);
    padding: 2rem; border-radius: 0 0.6rem 0.6rem 0;
    font-size: 1rem; line-height: 1.75;
  }}
  #analyze-result h3 {{
    font-family: 'EB Garamond', serif; font-size: 1.5rem; font-weight: 600;
    color: var(--mb-standard); margin-bottom: 1rem;
  }}
  #analyze-result h4 {{
    font-family: 'EB Garamond', serif; font-weight: 600;
    margin: 1.25rem 0 0.5rem; font-size: 1.15rem;
  }}
  #analyze-result p {{ margin-bottom: 0.65rem; }}
  #analyze-result ul, #analyze-result ol {{ margin: 0.35rem 0 0.65rem 1.75rem; }}
  #analyze-result li {{ margin-bottom: 0.3rem; }}
  #analyze-result strong {{ color: var(--ab-dark); font-weight: 600; }}
  #analyze-result em {{ color: var(--charcoal); opacity: 0.8; }}
  #analyze-result blockquote {{
    border-left: 3px solid var(--bl-standard);
    padding-left: 1rem; opacity: 0.75; margin: 0.75rem 0;
    font-style: italic; font-family: 'EB Garamond', serif;
  }}
  .analyze-via {{
    font-size: 0.85rem; color: var(--charcoal); opacity: 0.7; margin: -0.5rem 0 1rem;
  }}
  .analyze-via .muted {{ opacity: 0.75; }}
  .source-list {{
    margin-bottom: 1.25rem; padding-bottom: 1rem;
    border-bottom: 1px solid var(--beige); font-size: 0.95rem; opacity: 0.75;
  }}
  .source-item {{ margin-right: 0.5rem; }}
  .source-item a {{ color: var(--ab-standard); text-decoration: none; }}
  .source-item a:hover {{ text-decoration: underline; }}
  .status {{ text-align: center; opacity: 0.5; padding: 3rem 0; font-size: 1.05rem; }}
  .footer {{
    text-align: center; padding: 1.5rem; font-size: 0.85rem;
    color: var(--beige); font-family: 'Lexend', sans-serif;
  }}
  .footer a {{ color: var(--ab-standard); text-decoration: none; }}
</style>
</head>
<body>
<header>
  <h1>Heavenletters</h1>
  <p>Shared Search Result</p>
</header>
<main>
<div class="query-display">
  <div class="q">"{query}"</div>
  <div class="meta">{mode} &middot; {backend}</div>
</div>
{results_html}
{analysis_html}
</main>
<div class="footer">
  <a href="/">Search Heavenletters</a>
</div>
<script>const raw=document.getElementById('analysis-raw');if(raw){{document.getElementById('analysis-content').innerHTML=marked.parse(raw.textContent);raw.remove();}}</script>
</body>
</html>'''


# ── Helpers ─────────────────────────────────────────────────────────

@staticmethod
def _scrub(result: dict) -> SearchResult:
    meta = result.get("metadata", {})
    pn = meta.get("publish_number")
    if pn is not None:
        try:
            pn = int(pn)
        except (ValueError, TypeError):
            pn = None
    return SearchResult(
        id=result["id"],
        external_id=result.get("external_id"),
        title=result.get("title"),
        content=result["content"],
        metadata=meta,
        score=result.get("_score", 0.0),
        source=result.get("_source", "unknown"),
        permalink=meta.get("permalink"),
        publish_number=pn,
        published_date=meta.get("published_date"),
        excerpt=result.get("_excerpt"),
        match_type=result.get("_match_type"),
    )

SearchResponse._scrub = _scrub  # type: ignore
