"""Semantic + keyword hybrid search over the document store.

Supports dual vector stores (Vertex + local) with automatic failover.
"""

from __future__ import annotations

import re

import numpy as np

from .embedder import AutoEmbedder, Embedder, get_embedder
from .store import DocStore


# ── Quoted phrases ─────────────────────────────────────────────────

def extract_phrases(query: str) -> list[str]:
    """Double-quoted spans of a query, trimmed, via the single source of
    truth in DocStore (so parsing never drifts between modules)."""
    return DocStore.extract_phrases(query)


def phrase_pattern(phrase: str) -> re.Pattern:
    """Case-insensitive, whitespace-tolerant pattern for a phrase."""
    return re.compile(r"\s+".join(re.escape(w) for w in phrase.split()), re.IGNORECASE)


def phrase_filter_ids(store: DocStore, query: str, limit: int = 5000) -> set[int] | None:
    """Row IDs matching every quoted phrase, or None when nothing is quoted.

    An empty set means the corpus does not contain the quoted string; callers
    turn that into an empty result rather than a looser search.
    """
    phrases = extract_phrases(query)
    if not phrases:
        return None
    return store.ids_matching_phrases(phrases, limit=limit)


def _phrase_excerpt(content: str, phrases: list[str], max_length: int) -> str | None:
    """Excerpt centred on the first verbatim phrase occurrence, or None."""
    flat = re.sub(r"\s+", " ", content).strip()
    low = flat.lower()

    for phrase in phrases:
        needle = re.sub(r"\s+", " ", phrase).strip().lower()
        if not needle:
            continue
        idx = low.find(needle)
        if idx == -1:
            continue

        end = idx + len(needle)
        budget = max(max_length - len(needle), 40)
        start = max(0, idx - budget // 2)
        stop = min(len(flat), end + budget // 2)

        # Extend to word boundaries so nothing is clipped mid-word.
        while start > 0 and flat[start - 1].isalnum():
            start -= 1
        while stop < len(flat) and flat[stop].isalnum():
            stop += 1

        # Snug up to the start of the enclosing sentence when it is close by.
        sentence_start = max(
            flat.rfind(". ", 0, start),
            flat.rfind("! ", 0, start),
            flat.rfind("? ", 0, start),
        )
        if sentence_start != -1 and idx - sentence_start <= 120:
            start = sentence_start + 2

        excerpt = flat[start:stop].strip()
        if start > 0:
            excerpt = "…" + excerpt
        if stop < len(flat):
            excerpt += "…"
        return excerpt

    return None


# ── Excerpt generation ──────────────────────────────────────────────

def generate_excerpt(content: str, query: str, max_length: int = 300) -> str:
    """Extract the most relevant passage from content given a query.

    Strategy:
      0. If the query quotes a phrase, centre the excerpt on its verbatim
         occurrence (issue #9).
      1. Split content into sentences.
      2. Score each sentence by overlap with query terms.
      3. Return the best sentence ± surrounding context, up to max_length.
      4. Fall back to the first max_length chars if no good match.
    """
    phrases = extract_phrases(query)
    if phrases:
        exact = _phrase_excerpt(content, phrases, max_length)
        if exact:
            return exact

    query_terms = set(re.findall(r"\w+", query.lower()))
    if not query_terms:
        return _truncate(content, max_length)

    sentences = re.split(r"(?<=[.!?])\s+|\r?\n", content)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return _truncate(content, max_length)

    best_idx = 0
    best_score = -1
    for i, sent in enumerate(sentences):
        sent_terms = set(re.findall(r"\w+", sent.lower()))
        overlap = len(query_terms & sent_terms)
        if overlap > best_score:
            best_score = overlap
            best_idx = i

    if best_score == 0:
        return _truncate(content, max_length)

    excerpt_parts: list[str] = []
    total_len = 0
    start = max(0, best_idx - 1)

    for i in range(start, len(sentences)):
        if total_len + len(sentences[i]) > max_length:
            break
        excerpt_parts.append(sentences[i])
        total_len += len(sentences[i]) + 1
        if i > best_idx:
            break

    excerpt = " ".join(excerpt_parts)
    if len(content) > len(excerpt) + 10:
        excerpt += "…"
    return excerpt


def _truncate(text: str, max_length: int) -> str:
    text = text.replace("\r\n", " ").replace("\n", " ").strip()
    if len(text) <= max_length:
        return text
    return text[:max_length].rstrip() + "…"


# ── Query fragment extraction ──────────────────────────────────────

def _extract_fragments(query: str, max_fragments: int = 4) -> list[str]:
    """Break a long query into shorter sub-phrases for fallback search.

    When a user pastes a full sentence (especially a misquoted citation),
    the exact phrase won't match. This extracts progressively shorter
    trailing fragments — the assumption being that the most distinctive
    part of a quote is usually toward the end.

    Example: "The illusion created is that One ever existed as Two."
      → ["One ever existed as Two", "ever existed as Two", "existed as Two", "as Two"]
    """
    clean = re.sub(r'[.!?,;:]+$', '', query.strip())
    words = clean.split()
    n = len(words)

    fragments = []
    for frag_len in range(min(n, 6), 1, -1):
        frag = ' '.join(words[-frag_len:])
        if len(frag.split()) >= 3 and frag not in fragments:
            fragments.append(frag)
        if len(fragments) >= max_fragments:
            break

    return fragments


# ── Semantic search ─────────────────────────────────────────────────

def semantic_search(
    store: DocStore,
    query: str,
    top_k: int = 10,
    min_score: float = 0.0,
    embedder: Embedder | None = None,
    fallback_store: DocStore | None = None,
    allowed_ids: set[int] | None = None,
) -> list[dict]:
    """Embed query and return top-k documents by cosine similarity.

    Uses brute-force dot product against the (N, dim) vector matrix.
    With 6,617 documents and 768-dim vectors, this takes ~1ms on any
    hardware made after 2005.

    If embedder is an AutoEmbedder with a healthy primary, uses the
    primary store's vectors. On primary failure, automatically falls
    back to the fallback store's vectors (local bge-base embeddings).

    allowed_ids restricts scoring to those document row IDs — the hard
    phrase filter used when the query quotes a phrase.
    """
    if embedder is None:
        embedder = get_embedder()

    # Determine which vector store to use based on embedder health
    use_store = store
    if isinstance(embedder, AutoEmbedder):
        if embedder.primary_healthy:
            # Primary (Vertex) is healthy — prefer that store
            pass
        elif fallback_store is not None:
            use_store = fallback_store

    if len(use_store.vectors) == 0:
        return []

    q_vec = embedder.embed_query(query)

    # Validate dimension match
    if q_vec.shape[0] != use_store.vectors.shape[1]:
        raise ValueError(
            f"Query vector dim ({q_vec.shape[0]}) doesn't match "
            f"store vector dim ({use_store.vectors.shape[1]})"
        )

    if allowed_ids is not None:
        # Hard filter: score only rows whose documents contain every quoted
        # phrase. Row IDs are 1-based, vector row index is id - 1.
        candidate_rows = np.fromiter(
            (doc_id - 1 for doc_id in allowed_ids
             if 0 < doc_id <= len(use_store.vectors)),
            dtype=np.int64,
        )
        if candidate_rows.size == 0:
            return []
        scores = np.dot(use_store.vectors[candidate_rows], q_vec)
    else:
        candidate_rows = None
        scores = np.dot(use_store.vectors, q_vec)

    if top_k >= len(scores):
        top_indices = np.argsort(scores)[::-1]
    else:
        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    results = []
    for idx in top_indices:
        score = float(scores[idx])
        if score < min_score:
            continue
        # internal IDs are 1-based; cast for SQLite
        row_id = int(candidate_rows[idx]) + 1 if candidate_rows is not None else int(idx) + 1
        doc = use_store.get_document(row_id)
        if doc:
            doc["_score"] = round(score, 4)
            doc["_source"] = "semantic"
            doc["_excerpt"] = generate_excerpt(doc["content"], query)
            results.append(doc)

    return results


# ── Keyword search ──────────────────────────────────────────────────

def keyword_search(
    store: DocStore,
    query: str,
    top_k: int = 10,
    force_phrase: bool = False,
) -> list[dict]:
    """FTS5 keyword search with fallback cascade for long queries.

    If the full query returns too few results, tries progressively shorter
    trailing sub-phrases to catch near-matches (e.g. misquoted citations).
    Fragment results are scored lower and marked _match_type='fragment'.

    An explicit "quoted phrase" is a promise of exactness, so the cascade
    does not run for quoted queries: zero hits means the corpus does not
    contain that wording, not that something looser should be substituted.

    Set force_phrase=True to require adjacency (phrase matching) regardless
    of special characters in the query. Used for fragment fallback searches.
    """
    phrases = extract_phrases(query)
    results = store.keyword_search(query, limit=top_k, force_phrase=force_phrase)
    seen_ids = set()
    for r in results:
        seen_ids.add(r["id"])
        r["_source"] = "keyword"
        r["_score"] = round(1.0 / (abs(r.get("_rank", 1)) + 1), 4)
        r["_match_type"] = "exact"
        r["_excerpt"] = generate_excerpt(r["content"], query)

    # Fallback cascade: if too few exact results, try shorter fragments.
    # Skipped for quoted queries — see docstring.
    min_results = 3
    if not phrases and len(results) < min_results and len(query.split()) > 3:
        fragments = _extract_fragments(query)
        for i, frag in enumerate(fragments):
            frag_results = store.keyword_search(frag, limit=top_k, force_phrase=True)
            # Score penalty: longer (more distinctive) fragments get less penalty
            penalty = 0.6 - (i * 0.1)
            for r in frag_results:
                doc_id = r["id"]
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    r["_source"] = "keyword"
                    r["_score"] = round(
                        (1.0 / (abs(r.get("_rank", 1)) + 1)) * penalty, 4
                    )
                    r["_match_type"] = "fragment"
                    r["_excerpt"] = generate_excerpt(r["content"], frag)
                    results.append(r)

    return results


# ── Hybrid search ───────────────────────────────────────────────────

def hybrid_search(
    store: DocStore,
    query: str,
    top_k: int = 10,
    semantic_weight: float = 0.7,
    embedder: Embedder | None = None,
    fallback_store: DocStore | None = None,
) -> list[dict]:
    """Combine semantic and keyword results with reciprocal rank fusion.

    Retrieves top_k * 3 from each source, fuses with RRF, returns top_k.

    Uses dual vector stores with auto-failover: primary (Vertex) first,
    falls back to local (bge-base) on errors.

    Quoted phrases are a hard requirement: only letters containing every
    phrase are fused, so the default mode is exact when asked to be.
    """
    fetch_k = max(top_k * 3, 20)

    phrases = extract_phrases(query)
    allowed_ids = None
    if phrases:
        allowed_ids = store.ids_matching_phrases(phrases)
        if not allowed_ids:
            return []

    semantic_results = semantic_search(
        store, query, top_k=fetch_k, embedder=embedder,
        fallback_store=fallback_store, allowed_ids=allowed_ids,
    )
    keyword_results = keyword_search(store, query, top_k=fetch_k)
    if allowed_ids is not None:
        keyword_results = [r for r in keyword_results if r["id"] in allowed_ids]

    # Reciprocal Rank Fusion
    scores: dict[int, float] = {}
    docs: dict[int, dict] = {}

    k = 60  # RRF constant

    # Detect if keyword only found fragment matches (no exact phrase hits)
    has_exact_keyword = any(
        r.get("_match_type") == "exact" for r in keyword_results
    )
    kw_weight = (
        1 - semantic_weight
        if has_exact_keyword
        else max(1 - semantic_weight, 0.6)
    )
    if phrases:
        # Candidates are already exact; give lexical rank real weight rather
        # than treating the phrase match as a tie-breaker.
        kw_weight = max(1 - semantic_weight, 0.5)
    sem_weight = 1.0 - kw_weight

    for rank, doc in enumerate(semantic_results):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0) + sem_weight / (k + rank + 1)
        docs[doc_id] = doc

    for rank, doc in enumerate(keyword_results):
        doc_id = doc["id"]
        scores[doc_id] = scores.get(doc_id, 0) + kw_weight / (k + rank + 1)
        if doc_id not in docs:
            docs[doc_id] = doc

    sorted_ids = sorted(scores, key=scores.get, reverse=True)[:top_k]

    results = []
    for doc_id in sorted_ids:
        doc = docs[doc_id]
        doc["_score"] = round(scores[doc_id], 4)
        doc["_source"] = "hybrid"
        results.append(doc)

    return results
