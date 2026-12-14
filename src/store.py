"""SQLite-backed document store with numpy vector matrix.

Documents are stored in SQLite with FTS5 full-text search.
Embeddings live in memory-mapped .npy files — one per embedding backend.
Both Vertex (768-dim) and local bge-base (768-dim) share the same SQLite DB.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT UNIQUE,          -- original ID from source
    title       TEXT,
    content     TEXT NOT NULL,
    metadata    TEXT DEFAULT '{}',     -- JSON blob for extra fields
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
    title,
    content,
    content=docs,
    content_rowid=id
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS docs_ai AFTER INSERT ON docs BEGIN
    INSERT INTO docs_fts(rowid, title, content)
    VALUES (new.id, new.title, new.content);
END;

CREATE TRIGGER IF NOT EXISTS docs_ad AFTER DELETE ON docs BEGIN
    INSERT INTO docs_fts(docs_fts, rowid, title, content)
    VALUES ('delete', old.id, old.title, old.content);
END;

CREATE TRIGGER IF NOT EXISTS docs_au AFTER UPDATE ON docs BEGIN
    INSERT INTO docs_fts(docs_fts, rowid, title, content)
    VALUES ('delete', old.id, old.title, old.content);
    INSERT INTO docs_fts(rowid, title, content)
    VALUES (new.id, new.title, new.content);
END;
"""

# Default embedding dimension — matches both Vertex (768) and bge-base (768).
# Legacy MiniLM (384) is supported via the dim parameter.
DEFAULT_EMBEDDING_DIM = 768


class DocStore:
    """Manages documents in SQLite and embeddings in a .npy file.

    Each embedding backend gets its own .npy file (e.g. embeddings_vertex.npy,
    embeddings_local.npy) sharing the same docs.db.
    """

    def __init__(
        self,
        data_dir: str | Path = "data",
        dim: int = DEFAULT_EMBEDDING_DIM,
        vec_suffix: str = "vertex",
    ):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.db_path = self.data_dir / "docs.db"
        self.vec_suffix = vec_suffix
        self.vec_path = self.data_dir / f"embeddings_{vec_suffix}.npy"
        self._legacy_path = self.data_dir / "embeddings.npy"

        # Auto-detect dimension from existing file (handles legacy migrations)
        self.dim = self._detect_dim(vec_suffix) or dim

        self._conn: sqlite3.Connection | None = None
        self._vectors: np.ndarray | None = None
        self._vec_file_key: tuple[int, int] | None = None
        self.refresh_if_changed()

    # ── connection management ──────────────────────────────────────

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
        return self._conn

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── vector matrix ──────────────────────────────────────────────

    @property
    def vectors(self) -> np.ndarray:
        """Return (N, dim) embedding matrix, loading on first access.

        Checks the configured vec_path first, falls back to legacy
        embeddings.npy for migration compatibility.
        """
        if self._vectors is None:
            path = self.vec_path
            # The legacy file is the old local (MiniLM) store; only the local
            # suffix may read it. An `openai` store must never mistake a 384-dim
            # legacy file for its own vectors.
            if not path.exists() and self.vec_suffix == "local" and self._legacy_path.exists():
                path = self._legacy_path

            if path.exists():
                self._vectors = np.load(path, mmap_mode="r")
            else:
                self._vectors = np.empty((0, self.dim), dtype=np.float32)
        return self._vectors

    def reload_vectors(self):
        """Force reload vectors from disk (after ingestion)."""
        self._vectors = None
        self._vec_file_key = None
        return self.vectors

    def refresh_if_changed(self) -> bool:
        """Reload vectors and dimension when the .npy appeared or changed on disk.

        A server started before the embedding run holds an empty matrix and the
        default dimension; without this check semantic search would keep
        refusing to run until a restart.
        """
        p = self.vec_path
        if not p.exists() or p.stat().st_size == 0:
            return False
        st = p.stat()
        key = (st.st_mtime_ns, st.st_size)
        if self._vec_file_key == key:
            return False
        try:
            arr = np.load(p, mmap_mode="r")
        except (ValueError, OSError):
            return False
        if arr.ndim == 2 and arr.shape[1] > 0:
            self.dim = int(arr.shape[1])
        self._vectors = arr
        self._vec_file_key = key
        return True

    def save_vectors(self, vecs: np.ndarray):
        """Persist embedding matrix to disk."""
        np.save(self.vec_path, vecs.astype(np.float32))
        self.reload_vectors()

    @property
    def has_vectors(self) -> bool:
        """Whether this backend has ingested embeddings."""
        if self.vec_path.exists() and self.vec_path.stat().st_size > 0:
            return True
        # legacy embeddings.npy belongs to the local store only
        return bool(
            self.vec_suffix == "local"
            and self._legacy_path.exists()
            and self._legacy_path.stat().st_size > 0
        )

    def _detect_dim(self, vec_suffix: str = "") -> int | None:
        """Detect embedding dimension from an existing .npy file.

        Checks the configured vec_path first. For the 'local' suffix only,
        falls back to the legacy embeddings.npy (384-dim MiniLM).
        Returns None if no file exists.
        """
        paths = [self.vec_path]
        if vec_suffix == "local":
            paths.append(self._legacy_path)
        for p in paths:
            if p.exists() and p.stat().st_size > 0:
                try:
                    arr = np.load(p, mmap_mode="r")
                    return arr.shape[1]
                except (ValueError, IndexError, OSError):
                    continue
        return None

    # ── document operations ────────────────────────────────────────

    def add_documents(
        self,
        contents: list[str],
        embeddings: np.ndarray,
        external_ids: list[str] | None = None,
        titles: list[str] | None = None,
        metadata_list: list[dict] | None = None,
    ) -> list[int]:
        """Insert documents and append their embeddings. Returns row IDs."""
        n = len(contents)
        ids: list[int] = []

        cur = self.conn.cursor()
        for i in range(n):
            ext_id = external_ids[i] if external_ids else None
            title = titles[i] if titles else None
            meta = json.dumps(metadata_list[i]) if metadata_list else "{}"

            # Use INSERT OR IGNORE to handle re-ingestion of same external_id
            cur.execute(
                "INSERT OR IGNORE INTO docs (external_id, title, content, metadata) VALUES (?, ?, ?, ?)",
                (ext_id, title, contents[i], meta),
            )
            ids.append(cur.lastrowid if cur.lastrowid else 0)
        self.conn.commit()

        # Always append to existing vectors — for re-ingestion, the ingest
        # script clears old vectors first, so we start fresh and accumulate.
        existing = (
            np.load(self.vec_path, mmap_mode="r")
            if self.vec_path.exists() and self.vec_path.stat().st_size > 0
            else np.empty((0, self.dim), dtype=np.float32)
        )
        combined = np.vstack([existing, embeddings]) if len(existing) > 0 else embeddings
        self.save_vectors(combined)
        return ids

    def get_document(self, row_id: int) -> dict[str, Any] | None:
        """Retrieve a single document by its internal ID."""
        row = self.conn.execute(
            "SELECT id, external_id, title, content, metadata, created_at FROM docs WHERE id = ?",
            (row_id,),
        ).fetchone()
        if row is None:
            return None
        return _row_to_dict(row)

    def get_documents(self, row_ids: list[int]) -> list[dict[str, Any]]:
        """Retrieve multiple documents by internal IDs, preserving order."""
        if not row_ids:
            return []
        placeholders = ",".join("?" * len(row_ids))
        rows = self.conn.execute(
            f"SELECT id, external_id, title, content, metadata, created_at FROM docs WHERE id IN ({placeholders})",
            row_ids,
        ).fetchall()
        row_map = {r["id"]: r for r in rows}
        return [_row_to_dict(row_map[rid]) for rid in row_ids if rid in row_map]

    _PHRASE_RE = re.compile(r'"([^"]*)"')
    _FTS5_SYNTAX_CHARS = {'*', '"', '(', ')', "'"}
    _TRAILING_PUNCT = '.!?,;:'

    @classmethod
    def extract_phrases(cls, query: str) -> list[str]:
        """Return the double-quoted spans of a query as phrases.

        >>> DocStore.extract_phrases('"be still" "divine love"')
        ['be still', 'divine love']
        """
        return [p.strip() for p in cls._PHRASE_RE.findall(query) if p.strip()]

    @staticmethod
    def _quote_for_fts5(text: str) -> str:
        """Wrap text in an FTS5 string literal, doubling any inner quotes."""
        return '"' + text.replace('"', '""') + '"'

    @classmethod
    def _build_fts5_query(cls, query: str) -> str:
        """Build an FTS5 query that honours explicit quoting.

        Double-quoted spans become phrase literals. Remaining bare words
        become implicit-AND terms, quoted defensively when they contain
        FTS5 syntax characters or trailing sentence punctuation (keeps the
        issue #1 fix). Blanket-wrapping is gone, so `"be still" peace`
        means the phrase AND the word, and several quoted phrases AND
        together.
        """
        parts = [cls._quote_for_fts5(p) for p in cls.extract_phrases(query)]

        residual = cls._PHRASE_RE.sub(' ', query)
        for word in residual.split():
            bare = word.rstrip(cls._TRAILING_PUNCT)
            if not bare:
                continue
            if any(c in bare for c in cls._FTS5_SYNTAX_CHARS):
                parts.append(cls._quote_for_fts5(bare))
            else:
                parts.append(bare)

        return ' '.join(parts)

    def ids_matching_phrases(
        self, phrases: list[str], limit: int = 5000
    ) -> set[int]:
        """Row IDs of documents containing every phrase (AND).

        Used as a hard filter by hybrid/semantic modes. Returns an empty
        set when any phrase is absent, which callers treat as "no exact
        match" rather than "fall back to something looser".
        """
        cleaned = [re.sub(r'\s+', ' ', p).strip() for p in phrases]
        cleaned = [p for p in cleaned if p]
        if not cleaned:
            return set()
        safe = ' '.join(self._quote_for_fts5(p) for p in cleaned)
        rows = self.conn.execute(
            "SELECT rowid FROM docs_fts WHERE docs_fts MATCH ? LIMIT ?",
            (safe, limit),
        ).fetchall()
        return {int(r[0]) for r in rows}

    def keyword_search(
        self, query: str, limit: int = 20, force_phrase: bool = False
    ) -> list[dict[str, Any]]:
        """FTS5 keyword search. Returns matching documents."""
        if force_phrase:
            safe_query = self._quote_for_fts5(query)
        else:
            safe_query = self._build_fts5_query(query)
        rows = self.conn.execute(
            """
            SELECT d.id, d.external_id, d.title, d.content, d.metadata, d.created_at,
                   rank
            FROM docs_fts f
            JOIN docs d ON f.rowid = d.id
            WHERE docs_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (safe_query, limit),
        ).fetchall()
        results = []
        for row in rows:
            d = _row_to_dict(row)
            d["_rank"] = row["rank"]
            results.append(d)
        return results

    def count(self) -> int:
        """Total number of documents."""
        return self.conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]

    def clear_vectors(self):
        """Delete embedding vectors only (keep documents)."""
        if self.vec_path.exists():
            self.vec_path.unlink()
        self.reload_vectors()

    def clear(self):
        """Delete all documents and embeddings."""
        self.conn.execute("DELETE FROM docs")
        self.conn.commit()
        self.clear_vectors()

    def __len__(self) -> int:
        return self.count()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    if "metadata" in d and isinstance(d["metadata"], str):
        try:
            d["metadata"] = json.loads(d["metadata"])
        except (json.JSONDecodeError, TypeError):
            d["metadata"] = {}
    return d
