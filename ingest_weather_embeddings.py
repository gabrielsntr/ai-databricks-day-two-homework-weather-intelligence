"""Batch job: embed pending weather_documents rows into weather_embeddings.

Importable core (`run_embedding_pass`) plus a `__main__` CLI, so the same
logic runs from a local cron entry (scripts/cron_sync.sh), a Databricks Job
(notebooks/ingest_weather_embeddings.py), or a shell for manual runs.

psycopg2 + execute_values only, no Spark - INSTRUCTIONS.md Part 2 explicitly
rules out spark.write.jdbc for this pipeline.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass

from psycopg2.extras import execute_values

import embeddings
import lakebase
from settings import get_settings

logger = logging.getLogger(__name__)

# Documents processed - and committed - per transaction. Bounds how many
# chunks/vectors are held in memory at once, independent of corpus size or
# `limit`, and keeps the purge+insert for each group of documents atomic: a
# failure partway through a pass leaves every already-committed batch
# durably written and never touches documents outside that batch.
_DOCS_PER_BATCH = 25


@dataclass
class EmbedStats:
    """Summary of one embedding pass."""

    documents: int
    chunks: int
    deleted_stale: int
    skipped: int
    took_ms: float


def run_embedding_pass(batch_size: int = 32, limit: int | None = None, dry_run: bool = False) -> EmbedStats:
    """Find documents needing (re-)embedding, then embed them in batches.

    1. Select the IDs of documents that need (re-)embedding: no embedding
       rows yet, or rows whose content_hash no longer matches the
       document's current content_hash. `limit` is applied here, so
       selection, purge, and insert all agree on the same set of documents
       - a changed document outside the limit window is left untouched
       (still stale, still searchable on its old vectors) rather than
       purged with nothing re-inserted.
    2. Process those IDs in groups of `_DOCS_PER_BATCH`. For each group:
       chunk and encode its documents, then purge that group's existing
       chunks and insert the freshly embedded ones in a single transaction
       on a single connection, committed before moving on to the next
       group. The purge is scoped to the group's document IDs, never the
       whole table, and a failure mid-group rolls that group back instead
       of leaving it purged with nothing written.
    3. `dry_run=True` never issues a DELETE or INSERT - it only chunks text
       and counts what a real run would do (documents, chunks, and the rows
       a purge would remove), so a preview cannot destroy data.
    """
    start = time.perf_counter()
    settings = get_settings()
    documents_table = lakebase._validate_identifier(settings.documents_table)
    embeddings_table = lakebase._validate_identifier(settings.embeddings_table)

    pending_ids = _select_pending_document_ids(documents_table, embeddings_table, limit)

    documents_count = 0
    total_chunks = 0
    deleted_stale = 0
    skipped = 0

    for batch_ids in _batched(pending_ids, _DOCS_PER_BATCH):
        docs = _fetch_documents(documents_table, batch_ids)
        documents_count += len(docs)

        rows: list[tuple] = []
        for doc in docs:
            chunks = embeddings.chunk_text(doc["narrative_text"])
            if not chunks:
                skipped += 1
                continue
            total_chunks += len(chunks)
            if dry_run:
                continue
            vectors = embeddings.embed_texts(chunks, batch_size=batch_size)
            # strict=True: a chunk/vector length mismatch is a silent data-loss bug
            # (zip would drop the tail), so fail loudly instead.
            for chunk_index, (chunk_text_value, vector) in enumerate(
                zip(chunks, vectors, strict=True)
            ):
                rows.append(
                    (
                        f"{doc['id']}::{chunk_index}",
                        doc["id"],
                        chunk_index,
                        chunk_text_value,
                        doc["content_hash"],
                        embeddings.to_pgvector(vector),
                        settings.embedding_model,
                    )
                )
            logger.debug("embedded document %s (%d chunks)", doc["id"], len(chunks))

        if dry_run:
            # Read-only: report what the purge would remove without removing it.
            deleted_stale += _count_existing_chunks(embeddings_table, batch_ids)
            continue

        deleted_stale += _purge_and_insert(embeddings_table, batch_ids, rows)

    took_ms = (time.perf_counter() - start) * 1000
    return EmbedStats(
        documents=documents_count,
        chunks=total_chunks,
        deleted_stale=deleted_stale,
        skipped=skipped,
        took_ms=took_ms,
    )


def _batched(items: list[str], size: int) -> Iterator[list[str]]:
    """Yield successive `size`-length slices of `items` (the last may be shorter)."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _select_pending_document_ids(
    documents_table: str, embeddings_table: str, limit: int | None
) -> list[str]:
    """IDs of documents needing (re-)embedding, newest-synced first.

    A document is pending if it has no embedding rows at all, or if it has
    rows whose content_hash disagrees with the document's current
    content_hash (i.e. the narrative text changed since it was last
    embedded). This is computed up front, before any DELETE, so `limit`
    scopes the whole pass instead of only the anti-join half of it.
    """
    sql = f"""
        SELECT d.id
        FROM {documents_table} d
        WHERE length(btrim(d.narrative_text)) > 0
          AND (
              NOT EXISTS (
                  SELECT 1 FROM {embeddings_table} e WHERE e.document_id = d.id
              )
              OR EXISTS (
                  SELECT 1 FROM {embeddings_table} e
                  WHERE e.document_id = d.id AND e.content_hash <> d.content_hash
              )
          )
        ORDER BY d.synced_at DESC
    """
    params: list = []
    if limit is not None:
        sql += " LIMIT %s"
        params.append(limit)

    rows = lakebase.run_query(sql, params or None)
    return [row["id"] for row in rows]


def _fetch_documents(documents_table: str, ids: list[str]) -> list[dict]:
    """Full rows (including narrative_text) for exactly this batch's document IDs."""
    sql = f"""
        SELECT id, content_hash, narrative_text, source_type, location
        FROM {documents_table}
        WHERE id = ANY(%s)
        ORDER BY synced_at DESC
    """
    return lakebase.run_query(sql, (ids,))


def _count_existing_chunks(embeddings_table: str, ids: list[str]) -> int:
    """Rows a purge of these documents would remove. Dry-run reporting only - read-only."""
    sql = f"SELECT count(*) AS n FROM {embeddings_table} WHERE document_id = ANY(%s)"
    rows = lakebase.run_query(sql, (ids,))
    return rows[0]["n"] if rows else 0


def _purge_and_insert(embeddings_table: str, batch_ids: list[str], rows: list[tuple]) -> int:
    """Delete this batch's existing chunks and insert the freshly embedded
    ones in one transaction on one connection, then commit.

    The DELETE is scoped to `batch_ids` only, never the whole table, and the
    commit only happens after both statements succeed - `lakebase.get_connection`
    rolls back on any exception raised inside the `with` block, so a mid-batch
    failure (OOM, DB error, encode failure surfacing late) leaves this batch's
    chunks exactly as they were, not purged with nothing written back.
    """
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {embeddings_table} WHERE document_id = ANY(%s)",
                (batch_ids,),
            )
            deleted = cur.rowcount
            if rows:
                insert_sql = f"""
                    INSERT INTO {embeddings_table}
                        (id, document_id, chunk_index, chunk_text, content_hash, embedding, model_name, created_at)
                    VALUES %s
                    ON CONFLICT (id) DO UPDATE SET
                        chunk_text = EXCLUDED.chunk_text, content_hash = EXCLUDED.content_hash,
                        embedding = EXCLUDED.embedding, model_name = EXCLUDED.model_name,
                        created_at = now()
                """
                template = "(%s, %s, %s, %s, %s, %s::vector, %s, now())"
                execute_values(cur, insert_sql, rows, template=template, page_size=100)
        conn.commit()
    return deleted


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32, help="Chunks per encode() batch.")
    parser.add_argument("--limit", type=int, default=None, help="Max pending documents to embed.")
    parser.add_argument("--dry-run", action="store_true", help="Chunk and count without embedding or writing.")
    parser.add_argument("--verbose", action="store_true", help="Debug-level logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    stats = run_embedding_pass(batch_size=args.batch_size, limit=args.limit, dry_run=args.dry_run)

    suffix = " (dry run - no writes)" if args.dry_run else ""
    logger.info(
        "documents=%d chunks=%d deleted_stale=%d skipped=%d took_ms=%.1f%s",
        stats.documents,
        stats.chunks,
        stats.deleted_stale,
        stats.skipped,
        stats.took_ms,
        suffix,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
