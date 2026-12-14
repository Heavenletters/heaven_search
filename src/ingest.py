"""Ingest Heavenletters from JSON batches.

Expected format — one JSON file per batch of 100:

    [
        {
            "id": "HL-0001",          // optional — external ID
            "title": "The Topic",     // optional
            "content": "Full text...", // required
            ...any other fields...     // stored in metadata
        },
        ...
    ]

Usage:
    python -m src.ingest data/batch_001.json --backend vertex
    python -m src.ingest data/batch_*.json --backend local
    python -m src.ingest data/batch_*.json --backend vertex  # re-ingest for new model
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .embedder import get_embedder, get_dim
from .store import DocStore


def load_batch(path: Path) -> list[dict]:
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array in {path}, got {type(data).__name__}")
    return data


def ingest_batch(
    store: DocStore,
    documents: list[dict],
    batch_size: int = 32,
    backend: str = "vertex",
):
    """Embed and store a batch of documents using the specified backend."""
    embedder = get_embedder(backend)
    contents = []
    external_ids = []
    titles = []
    metadata_list = []

    for doc in documents:
        content = doc.get("content", doc.get("text", doc.get("body", "")))
        if not content:
            print(f"  ⚠ skipping document with empty content: {doc.get('id', doc.get('nid', '?'))}")
            continue
        contents.append(content)

        ext_id = doc.get("id", doc.get("nid", doc.get("publish_number", None)))
        title = doc.get("title", None)
        meta = {k: v for k, v in doc.items() if k not in ("id", "title", "content", "text")}

        external_ids.append(str(ext_id) if ext_id is not None else None)
        titles.append(title)
        metadata_list.append(meta)

    if not contents:
        print("  No valid documents in batch.")
        return

    dim = embedder.dim
    print(f"  Embedding {len(contents)} documents with {backend} ({dim}-dim)...")
    embeddings = embedder.embed_texts(contents, batch_size=batch_size)

    print(f"  Storing to database ({store.vec_path.name})...")
    ids = store.add_documents(
        contents=contents,
        embeddings=embeddings,
        external_ids=external_ids,
        titles=titles,
        metadata_list=metadata_list,
    )
    print(f"  ✓ Stored {len(ids)} documents (IDs: {ids[0]} — {ids[-1]})")


SUFFIX = {"vertex": "vertex", "openai": "openai", "local": "local", "minilm": "local"}


def main():
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Ingest Heavenletters from JSON batches")
    ap.add_argument("files", nargs="+", help="batch JSON files or glob patterns")
    ap.add_argument("--backend", default=os.environ.get("EMBEDDING_BACKEND", "vertex"),
                    choices=sorted(SUFFIX))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--allow-existing", action="store_true",
                    help="append to a docs.db that already has rows (external_id is "
                         "INSERT OR IGNORE, so a repeated id would still append a "
                         "vector and shift every row after it)")
    args = ap.parse_args()

    backend = args.backend
    dim = get_dim(backend)
    store = DocStore(args.data_dir, dim=dim, vec_suffix=SUFFIX[backend])

    existing = store.count()
    if existing and not args.allow_existing:
        print(f"refusing: {store.db_path} already holds {existing} documents.\n"
              f"  Build the corpus into a fresh data directory, or pass --allow-existing\n"
              f"  only when you know every external_id is new.", file=sys.stderr)
        sys.exit(2)

    # Expand glob patterns
    paths: list[Path] = []
    for arg in args.files:
        expanded = sorted(Path().glob(arg))
        if expanded:
            paths.extend(expanded)
        else:
            p = Path(arg)
            if p.exists():
                paths.append(p)
            else:
                print(f"  warning: file not found: {arg}", file=sys.stderr)

    if not paths:
        print("No valid files found.", file=sys.stderr)
        sys.exit(1)

    print(f"Backend: {backend} ({dim}-dim)")
    print(f"Vector file: {store.vec_path}")
    print(f"Database: {store.db_path}")
    print(f"Documents before: {existing}")
    print()

    for path in paths:
        print(f"Processing: {path.name}")
        try:
            docs = load_batch(path)
            ingest_batch(store, docs, batch_size=args.batch_size, backend=backend)
        except Exception as e:
            print(f"  error: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            sys.exit(1)

    print(f"\nDocuments after: {store.count()}")
    store.close()


if __name__ == "__main__":
    main()
