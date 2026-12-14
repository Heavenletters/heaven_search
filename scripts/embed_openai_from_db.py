"""Build the OpenAI vector file (embeddings_openai.npy) from the rows in docs.db.

Reads `docs` in rowid order, embeds each row's content with the OpenAI
embeddings API, and writes `embeddings_openai.npy` so that vector row i is doc
id i+1 (the mapping semantic_search relies on). Resumable: checkpoints to
`embeddings_openai.npy.part` every batch, so an interruption costs one batch.
Never touches the documents themselves.

Usage:
    OPENAI_API_KEY=sk-... python3 scripts/embed_openai_from_db.py \
        [--data-dir data] [--model text-embedding-3-large] [--dim 1024] [--fresh]

Cost and token use are printed at the end.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embedder import OpenAIEmbedder
from src.store import DocStore

PRICE_PER_MTOK = {
    "text-embedding-3-large": 0.13,
    "text-embedding-3-small": 0.02,
    "text-embedding-ada-002": 0.10,
}
CHECKPOINT_EVERY = 4  # batches


def _atomic_save(path: Path, matrix: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, matrix)
    tmp.rename(path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing .part checkpoint")
    args = ap.parse_args()

    embedder = OpenAIEmbedder(model=args.model, dim=args.dim)
    if not embedder.available:
        print("OPENAI_API_KEY is not set", file=sys.stderr)
        return 2

    data_dir = Path(args.data_dir)
    store = DocStore(data_dir, dim=embedder.dim, vec_suffix="openai")
    part_path = store.vec_path.with_name(store.vec_path.name + ".part")
    if args.fresh:
        part_path.unlink(missing_ok=True)

    if not store.db_path.exists():
        print(f"no {store.db_path}: ingest the corpus first", file=sys.stderr)
        return 2
    conn = sqlite3.connect(str(store.db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, content FROM docs ORDER BY id").fetchall()
    conn.close()
    n = len(rows)
    if n == 0:
        print("docs.db has no documents", file=sys.stderr)
        return 2
    ids = [r["id"] for r in rows]
    if ids != list(range(1, n + 1)):
        print(f"ERROR: doc ids are not contiguous 1..{n} (min={min(ids)} max={max(ids)}); "
              "alignment cannot be guaranteed", file=sys.stderr)
        return 1
    contents = [r["content"] for r in rows]

    chunks: list[np.ndarray] = []
    start = 0
    if part_path.exists():
        partial = np.load(part_path)
        start = int(partial.shape[0])
        if 0 < start <= n:
            chunks.append(partial[:start])
            print(f"resuming from checkpoint at {start}/{n}")
        elif start > n:
            print("checkpoint is longer than the corpus; ignoring it")
            start = 0
    if start == 0:
        print(f"embedding {n} documents with {embedder.model} ({embedder.dim}-dim)")

    t0 = time.time()
    batches = 0
    for i in range(start, n, args.batch_size):
        batch = contents[i:i + args.batch_size]
        vecs = embedder.embed_texts(batch)
        if vecs.shape != (len(batch), embedder.dim):
            print(f"ERROR: shape {vecs.shape} != ({len(batch)}, {embedder.dim})", file=sys.stderr)
            return 1
        chunks.append(vecs.astype(np.float32))
        batches += 1
        done = min(i + args.batch_size, n)
        if batches % CHECKPOINT_EVERY == 0 or done == n:
            matrix = np.vstack(chunks).astype(np.float32)
            _atomic_save(part_path, matrix)
            rate = done / max(time.time() - t0, 1e-6)
            print(f"  {done}/{n} ({rate:.0f} docs/s, ETA {(n - done) / max(rate, 1e-6) / 60:.1f} min)",
                  flush=True)

    matrix = np.vstack(chunks).astype(np.float32)
    if matrix.shape != (n, embedder.dim):
        print(f"ERROR: final shape {matrix.shape} != ({n}, {embedder.dim})", file=sys.stderr)
        return 1
    _atomic_save(store.vec_path, matrix)
    part_path.unlink(missing_ok=True)

    tokens = embedder.last_usage.get("total_tokens", 0)
    price = PRICE_PER_MTOK.get(embedder.model, 0.0)
    cost = tokens / 1_000_000 * price
    print(f"saved {store.vec_path}  shape={matrix.shape}")
    print(f"tokens used: {tokens:,}  estimated cost: ${cost:.2f} "
          f"(at ${price}/M for {embedder.model})")
    print("alignment: vector row i corresponds to doc id i+1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
