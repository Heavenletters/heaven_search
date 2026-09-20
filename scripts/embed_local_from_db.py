"""Build the local (bge-base, 768-dim) vector file from docs already in docs.db.

RESUMABLE: checkpoints to `embeddings_local.npy.part` every N batches, so a
power loss or kill only loses the batches since the last checkpoint. On restart
the script detects the partial file and resumes from the last saved row.

Reads documents in rowid order (1..N), embeds them with the local backend, and
writes embeddings_local.npy so that vector row `i` corresponds to doc id `i+1`.
This guarantees alignment with the SQLite docs table regardless of how the
documents were originally ingested.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.embedder import get_embedder
from src.store import DEFAULT_EMBEDDING_DIM, DocStore

BATCH_SIZE = 32
CHECKPOINT_EVERY = 20  # batches between checkpoints (~640 docs)


def _atomic_save(path: Path, matrix: np.ndarray) -> None:
    """Write matrix to path atomically: tmp file + rename (crash-safe on POSIX).

    Note: np.save appends ".npy" unless the filename already ends with it,
    so the tmp file must end in .npy or the rename target won't exist.
    """
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, matrix)
    tmp.rename(path)


def _progress(done: int, n: int, t0: float) -> str:
    elapsed = time.time() - t0
    rate = done / elapsed if elapsed > 0 else 0.0
    eta_min = (n - done) / rate / 60 if rate > 0 else 0.0
    return f"  {done}/{n}  ({rate:.1f} docs/s, ETA {eta_min:.0f} min)"


def main() -> None:
    data_dir = Path("data")
    store = DocStore(data_dir, dim=DEFAULT_EMBEDDING_DIM, vec_suffix="local")
    part_path = store.vec_path.with_suffix(store.vec_path.suffix + ".part")

    conn = sqlite3.connect(str(store.db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, content FROM docs ORDER BY id").fetchall()
    n = len(rows)
    conn.close()

    if n == 0:
        print("No documents in docs.db. Ingest some data first.")
        sys.exit(1)

    ids = [r["id"] for r in rows]
    # Sanity check: doc ids must be a contiguous 1..n sequence for
    # the "row i -> doc id i+1" mapping in semantic_search to hold.
    if ids != list(range(1, n + 1)):
        print(f"ERROR: doc ids are not contiguous 1..{n} (min={min(ids)}, max={max(ids)}).")
        print("Alignment cannot be guaranteed. Aborting.")
        sys.exit(1)

    contents = [r["content"] for r in rows]

    # Resume from checkpoint if present
    chunks: list[np.ndarray] = []
    start = 0
    if part_path.exists():
        partial = np.load(part_path)
        start = int(partial.shape[0])
        if start > 0:
            chunks.append(partial)
            print(f"Resuming from checkpoint: {start}/{n} docs already embedded")
        else:
            print("Empty checkpoint found; starting fresh.")
        if start >= n:
            print("Checkpoint already complete; finalizing.")
            _atomic_save(store.vec_path, partial.astype(np.float32))
            part_path.unlink(missing_ok=True)
            print(f"Saved to {store.vec_path}")
            return
    else:
        print(f"Fresh run: embedding {n} documents with local bge-base (768-dim)...")

    embedder = get_embedder("local")

    t0 = time.time()
    batch_count = 0
    for i in range(start, n, BATCH_SIZE):
        batch = contents[i : i + BATCH_SIZE]
        chunks.append(embedder.embed_texts(batch, batch_size=BATCH_SIZE))
        done = min(i + BATCH_SIZE, n)
        batch_count += 1

        if done % 640 == 0 or done == n:
            print(_progress(done, n, t0), flush=True)

        # Periodic checkpoint so a power loss costs only the last few batches
        if batch_count % CHECKPOINT_EVERY == 0 or done == n:
            matrix_so_far = np.vstack(chunks).astype(np.float32)
            _atomic_save(part_path, matrix_so_far)
            print(f"  [checkpoint saved: {matrix_so_far.shape}]", flush=True)

    matrix = np.vstack(chunks).astype(np.float32)
    print(f"Final matrix shape: {matrix.shape}")

    _atomic_save(store.vec_path, matrix)
    print(f"Saved to {store.vec_path}")
    part_path.unlink(missing_ok=True)
    print("Removed checkpoint file")
    print("Alignment verified: vector row i corresponds to doc id i+1")


if __name__ == "__main__":
    main()
