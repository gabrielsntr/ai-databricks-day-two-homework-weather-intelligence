"""Embedding model singleton, text chunking, and pgvector formatting.

HF_HOME / HF_HUB_CACHE are pointed at a writable directory before
sentence-transformers is imported, because the Databricks Apps filesystem is
largely read-only and the library's default cache location lives under the
user's home directory, which may not be writable there.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence

_CACHE_DIR = os.environ.get("EMBEDDING_CACHE_DIR", "/tmp/.cache/huggingface")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", _CACHE_DIR)
os.environ.setdefault("HF_HUB_CACHE", _CACHE_DIR)

from sentence_transformers import SentenceTransformer

from settings import get_settings

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


def get_model() -> SentenceTransformer:
    """Process-wide singleton embedding model.

    Loaded lazily on first use (not at import time) and guarded by a lock so
    concurrent callers in the threadpool don't race to load it twice.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                settings = get_settings()
                _model = SentenceTransformer(settings.embedding_model, cache_folder=_CACHE_DIR)
    return _model


def warmup() -> None:
    """Force the model to load and run one throwaway encode.

    Called from the FastAPI lifespan so the first real request doesn't pay
    the (slow) model-load cost.
    """
    get_model().encode(["warmup"], normalize_embeddings=True)


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Slide a window of `size` characters over `text`, stepping by
    `max(1, size - overlap)` each time.

    - Never emits an empty or whitespace-only chunk.
    - Always emits at least one chunk for non-empty input.
    - Prefers breaking at the last whitespace in the final 15% of a window,
      so chunks don't split mid-word, but only when that break point still
      leaves a non-empty piece.
    - Terminates even when `overlap >= size`: the step is clamped to at
      least 1, so `start` always advances and the loop can't spin forever.
    """
    settings = get_settings()
    size = settings.chunk_size if size is None else size
    overlap = settings.chunk_overlap if overlap is None else overlap
    size = max(1, size)
    step = max(1, size - overlap)

    stripped = text.strip()
    if not stripped:
        return []

    chunks: list[str] = []
    n = len(stripped)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            window_len = end - start
            tail_start = start + int(window_len * 0.85)
            break_at = stripped.rfind(" ", tail_start, end)
            if break_at > start:
                end = break_at
        piece = stripped[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start += step

    return chunks if chunks else [stripped]


def embed_texts(texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
    """Encode a batch of texts into normalized embedding vectors.

    Not threaded: sentence-transformers already batches internally and the
    work is GIL-bound (numpy/torch tensor math releases the GIL only inside
    the C/C++ kernels, not around the Python batching loop), so extra Python
    threads here would add contention without adding throughput. The
    concurrency that actually pays off in this pipeline is I/O bound - see
    weather_client.harvest, which fans HTTP requests out across threads.
    """
    model = get_model()
    vectors = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vector.tolist() for vector in vectors]


def embed_query(text: str) -> list[float]:
    """Encode a single query string the same way as ingestion.

    Using the same normalize_embeddings=True path keeps cosine distance
    consistent between query and stored vectors.
    """
    return embed_texts([text], batch_size=1)[0]


def to_pgvector(vec: Sequence[float]) -> str:
    """Format a vector as a pgvector literal: square brackets, comma-separated.

    `{...}` is Postgres ARRAY literal syntax, not pgvector's - using it here
    would fail the `::vector` cast. This must produce `[0.1,0.2,...]`.
    """
    return "[" + ",".join(str(float(x)) for x in vec) + "]"
