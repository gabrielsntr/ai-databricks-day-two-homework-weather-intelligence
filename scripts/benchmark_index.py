"""HNSW index benchmark: query latency and recall, with vs. without the index.

Stretch goal 5 (INSTRUCTIONS.md, spec section 11). Drops the HNSW index on
the configured embeddings table (named idx_{embeddings_table}_hnsw, matching
lakebase.ensure_schema() — never hardcode this, or a non-default
WEATHER_EMBEDDINGS_TABLE turns the "exact" baseline into a silent no-op that
still runs with the real index in place), forces a sequential-scan baseline,
then rebuilds the index and compares. The index is always recreated in a
`finally` block, even on failure or Ctrl-C: leaving a user's database
without its index because this script crashed is the worst outcome here.
(That `finally` cannot run if the process is killed outright — SIGKILL, OOM,
container eviction — see the "Notes" section of the generated report.)

Only one run executes at a time within a process (see _run_lock); this does
not extend across processes, so don't run the CLI and the API's benchmark
endpoint concurrently against the same database.

Usable as a library (`run_benchmark`) or as a CLI:

    python scripts/benchmark_index.py [--runs N] [--top-k K] [--output PATH]

`run_benchmark` returns a plain dict so `POST /weather/benchmark` can
serialize it directly.
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# Repo root modules (embeddings, lakebase, settings) live one directory up
# from this script, not on sys.path when invoked as `python
# scripts/benchmark_index.py` — Python only puts the script's own directory
# on sys.path, not the CWD. `python -m scripts.benchmark_index` or importing
# `run_benchmark` from an app that already has the repo root on its path
# doesn't need this, but this makes the documented CLI form work too.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from embeddings import embed_query, to_pgvector
from lakebase import get_connection, run_query, validate_identifier
from settings import get_settings

logger = logging.getLogger(__name__)

MIN_ROWS = 50
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "benchmark.md"

# Only one benchmark run at a time *within this process*. Two concurrent runs
# would interleave DROP/CREATE INDEX calls on the same table — run B's drop
# could land inside run A's "indexed" phase, silently timing an un-indexed
# query as if it were the HNSW result. This lock does not protect against a
# second OS process (e.g. the CLI run manually while the API is also
# running a benchmark) touching the same database concurrently; that is a
# known, undocumented-in-code limitation — avoid doing it.
_run_lock = threading.Lock()

# Twelve bundled realistic weather queries. Fixed on purpose so benchmark
# runs are comparable across index configurations and over time.
SAMPLE_QUERIES = [
    "flash flood risk this weekend near rivers and low-lying areas",
    "coastal wind advisory for small craft and beach conditions",
    "overnight snow accumulation and reduced visibility on roads",
    "severe thunderstorm with large hail and damaging wind gusts",
    "heat advisory with dangerously high temperatures and humidity",
    "freezing rain making bridges and overpasses icy",
    "tornado warning with rotation detected on radar",
    "dense fog advisory reducing visibility on highways",
    "high surf and dangerous rip currents along the coastline",
    "winter storm warning with heavy snow and blowing wind",
    "red flag warning for wildfire risk and low humidity",
    "extended multi-day forecast outlook with a warming trend",
]


class BenchmarkDisabledError(RuntimeError):
    """Raised when ENABLE_BENCHMARK is false. The API turns this into a 409."""


class InsufficientDataError(RuntimeError):
    """Raised when weather_embeddings has too few rows for a meaningful benchmark."""


@dataclass
class _PhaseResult:
    """Timing + top-k ids collected for one phase (baseline or indexed).

    Two id sets are kept per query: document ids and chunk ids (the
    weather_embeddings primary key). They answer different questions — see
    _recall_at_k and the "Recall" section of the generated Markdown.
    """

    name: str
    latencies_ms: list[float] = field(default_factory=list)
    top_k_document_ids: dict[str, list[str]] = field(default_factory=dict)
    top_k_chunk_ids: dict[str, list[str]] = field(default_factory=dict)

    @property
    def p50(self) -> float:
        return _percentile(self.latencies_ms, 50)

    @property
    def p95(self) -> float:
        return _percentile(self.latencies_ms, 95)

    @property
    def mean(self) -> float:
        return statistics.mean(self.latencies_ms) if self.latencies_ms else 0.0


def _percentile(data: list[float], pct: float) -> float:
    """Linear-interpolated percentile. Plain implementation so this has no
    dependency on a specific statistics-module version's quantile behavior."""
    if not data:
        return 0.0
    ordered = sorted(data)
    k = (len(ordered) - 1) * (pct / 100)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


# Identifier validation lives in lakebase so there is exactly one
# implementation. It used to be copy-pasted into four modules, and that is
# precisely how two interpolation sites ended up with no validation at all
# until a security review found them.
_validate_identifier = validate_identifier


def _index_name(embeddings_table: str) -> str:
    """The HNSW index name, derived the same way lakebase.ensure_schema()
    derives it: idx_{embeddings_table}_hnsw.

    Must NOT be a hardcoded constant — a hardcoded "idx_weather_embeddings_
    hnsw" only happens to match when WEATHER_EMBEDDINGS_TABLE is left at its
    default. With any other table name, DROP INDEX IF EXISTS <wrong name>
    is a silent no-op: the "exact" baseline phase would still run WITH the
    real index in place, corrupting the whole measurement instead of just
    failing loudly. embeddings_table is assumed already validated by
    _validate_identifier, so the concatenation below stays a valid
    identifier too.
    """
    return f"idx_{embeddings_table}_hnsw"


def _row_count(embeddings_table: str) -> int:
    rows = run_query(f"SELECT count(*) AS n FROM {embeddings_table}")
    return int(rows[0]["n"])


def _duplicate_chunk_text_rate(embeddings_table: str) -> float:
    """Share of weather_embeddings rows whose chunk_text is a duplicate of
    another row's, e.g. because NWS reissues identical advisory text across
    zones. Explains gaps between chunk-level and document-level recall:
    duplicate vectors let the index "miss" the exact chunk row the exact scan
    picked while still returning a chunk with identical (or near-identical)
    text from a different document, which recovers document-level recall but
    not chunk-level recall."""
    rows = run_query(
        f"SELECT count(*) AS total, count(DISTINCT chunk_text) AS distinct_count FROM {embeddings_table}"
    )
    total = int(rows[0]["total"])
    distinct = int(rows[0]["distinct_count"])
    if total == 0:
        return 0.0
    return 1 - (distinct / total)


def _drop_index(embeddings_table: str) -> None:
    index_name = _index_name(embeddings_table)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(f"DROP INDEX IF EXISTS {index_name}")
        conn.commit()


def _create_index(embeddings_table: str) -> None:
    """Recreate the HNSW index and refresh planner statistics.

    Idempotent (`IF NOT EXISTS`) so it is safe to call this both on the
    normal success path and again from the `finally` safety net below.
    """
    index_name = _index_name(embeddings_table)
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {index_name} "
                f"ON {embeddings_table} USING hnsw (embedding vector_cosine_ops)"
            )
        conn.commit()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(f"ANALYZE {embeddings_table}")
        conn.commit()


def _run_phase(
    name: str,
    query_vecs: dict[str, str],
    top_k: int,
    runs: int,
    documents_table: str,
    embeddings_table: str,
    setup_sql: str | None,
) -> _PhaseResult:
    """Run every query `runs` times (plus one discarded warmup) and time only
    the SQL execution — query embedding happened once, up front, by the caller."""
    sql = (
        f"SELECT d.id AS document_id, e.id AS chunk_id "
        f"FROM {embeddings_table} e "
        f"JOIN {documents_table} d ON d.id = e.document_id "
        f"ORDER BY e.embedding <=> %(vec)s::vector "
        f"LIMIT %(top_k)s"
    )
    result = _PhaseResult(name=name)
    with get_connection() as conn:
        try:
            with conn.cursor() as cur:
                if setup_sql:
                    cur.execute(setup_sql)
                for query_text, vec in query_vecs.items():
                    params = {"vec": vec, "top_k": top_k}

                    # Warmup run, discarded: the first execution pays for
                    # plan caching (and, on a cold process, model load) and
                    # would otherwise bias the timed measurements.
                    cur.execute(sql, params)
                    cur.fetchall()

                    document_ids: list[str] = []
                    chunk_ids: list[str] = []
                    for _ in range(runs):
                        start = time.perf_counter()
                        cur.execute(sql, params)
                        rows = cur.fetchall()
                        result.latencies_ms.append((time.perf_counter() - start) * 1000)
                        document_ids = [row["document_id"] for row in rows]
                        chunk_ids = [row["chunk_id"] for row in rows]
                    result.top_k_document_ids[query_text] = document_ids
                    result.top_k_chunk_ids[query_text] = chunk_ids
            conn.rollback()  # read-only phase; leave no open transaction behind
        except Exception:
            conn.rollback()
            raise
    return result


def _recall_at_k(indexed_ids: dict[str, list[str]], exact_ids: dict[str, list[str]], top_k: int) -> float:
    """mean over queries of |indexed ∩ exact| / k.

    Called twice with two different id spaces:
    - chunk ids (weather_embeddings.id) — the honest measure of what the
      HNSW index actually did, since it indexes chunk vectors, not documents.
    - document ids — the user-facing relevance measure: a hit still counts
      if the index returned a different chunk of the document the exact scan
      would have returned.

    The two numbers can land on either side of each other, and both
    directions are real, not bugs:
    - Duplicate chunk_text across documents (e.g. NWS reissuing identical
      advisory text per zone) can push document-level recall *above*
      chunk-level: two different chunk ids carrying the same text both
      "count" as correct once reduced to their parent document id.
    - Multiple chunks of the *same* document crowding a single query's own
      top-k can push document-level recall *below* chunk-level: deduplicating
      ids to document ids shrinks both the ground-truth and indexed sets
      below `top_k`, which caps how much they can overlap, independent of
      how good the underlying chunk-level match was.
    """
    if top_k <= 0 or not exact_ids:
        return 0.0
    scores = []
    for query_text, exact in exact_ids.items():
        indexed = indexed_ids.get(query_text, [])
        scores.append(len(set(indexed) & set(exact)) / top_k)
    return statistics.mean(scores) if scores else 0.0


def _recall_direction_note(recall_chunk: float, recall_document: float) -> str:
    """A one-line, honest read of which way document-level recall moved
    relative to chunk-level on this specific run, and why — rather than
    asserting a single fixed direction that the actual numbers might
    contradict on any given corpus or query set."""
    if recall_document > recall_chunk:
        return (
            "On this run, document-level recall reads **higher** than "
            "chunk-level: duplicate chunk_text across different documents let "
            "the index return a text-identical chunk from a different "
            "document and still count as a document-level hit, even where it "
            "missed at the chunk level."
        )
    if recall_document < recall_chunk:
        return (
            "On this run, document-level recall reads **lower** than "
            "chunk-level: several of a query's own top-k chunks came from "
            "the same document, so the document-level ground-truth and "
            "indexed sets are smaller than top_k, which caps their possible "
            "overlap regardless of how good the underlying chunk match was. "
            "That is a property of this corpus's chunk-per-document density, "
            "not a defect."
        )
    return "The two measures are equal on this run."


def _render_markdown(result: dict) -> str:
    b = result["exact"]
    i = result["indexed"]
    dup_pct = result["duplicate_chunk_text_rate"] * 100
    lines = [
        "# HNSW Benchmark",
        "",
        f"Ran against **{result['row_count']}** embedded chunks in `weather_embeddings`, "
        f"{result['runs']} timed run(s) per query after 1 discarded warmup run, "
        f"`top_k={result['top_k']}`.",
        "",
        "| Phase | p50 (ms) | p95 (ms) | mean (ms) |",
        "|---|---|---|---|",
        f"| Exact (no index, seq scan) | {b['p50_ms']:.2f} | {b['p95_ms']:.2f} | {b['mean_ms']:.2f} |",
        f"| HNSW (indexed) | {i['p50_ms']:.2f} | {i['p95_ms']:.2f} | {i['mean_ms']:.2f} |",
        "",
        f"**Speedup (mean, baseline / indexed):** {result['speedup']:.2f}x",
        "",
        "## Recall",
        "",
        f"**Recall@{result['top_k']} (chunk-level):** {result['recall_at_k_chunk']:.3f} — headline number. "
        "Compares the weather_embeddings row ids (`e.id`) the HNSW-indexed query returned "
        "against the ones the exact scan returned. This is what the index actually did: "
        "it operates on chunk vectors, not documents.",
        "",
        f"**Recall@{result['top_k']} (document-level):** {result['recall_at_k_document']:.3f} — "
        "compares document ids instead of chunk ids. A hit still counts if the index "
        "returned a *different* chunk belonging to the same document the exact scan "
        "would have returned. This is the more forgiving, user-facing relevance measure.",
        "",
        _recall_direction_note(result["recall_at_k_chunk"], result["recall_at_k_document"]),
        "",
        f"**Duplicate chunk_text rate:** {dup_pct:.1f}% of rows in `weather_embeddings` "
        "share their exact chunk_text with at least one other row (`count(*)` vs. "
        "`count(DISTINCT chunk_text)`). NWS commonly reissues identical advisory text "
        "across zones, producing near-identical vectors for different documents — one "
        "of the two mechanisms above that can pull chunk-level and document-level "
        "recall apart. The other is chunk density per document (see above); both are "
        "read together, not in isolation.",
        "",
        "## Queries",
        "",
    ]
    lines += [f"{n}. {q}" for n, q in enumerate(result["query_texts"], start=1)]
    lines += [
        "",
        "## Notes",
        "",
        "- HNSW is an approximate nearest-neighbor index. Recall below 1.0 is "
        "expected and correct, not a defect — it trades a small amount of "
        "accuracy for large latency and index-build wins. Recall is tunable "
        "at query time with `SET hnsw.ef_search = <value>` (default 40); "
        "raising it trades latency for recall.",
        "- On a small corpus, Postgres's planner may legitimately pick a "
        "sequential scan even with the index present, because a seq scan "
        "can beat an index scan below some row count. A small or negative "
        "speedup here is a real result of that decision, not a bug — read "
        "it alongside the row count above.",
        "- This benchmark drops and rebuilds the index. Do not run it "
        "against a shared or production Lakebase instance without "
        "confirming first; the index is always restored, but concurrent "
        "searches fall back to a sequential scan while it is missing.",
        "- The index is always rebuilt in a `finally` block, on both normal "
        "exit and exceptions (verified, including on a simulated crash mid-"
        "run). That block cannot run if the process is killed outright — "
        "SIGKILL, an out-of-memory kill, or a container eviction all skip "
        "`finally`. If that happens, check `select indexname from pg_indexes "
        "where tablename='weather_embeddings'` and, if the HNSW index is "
        "missing, rerun this script or `sql/03_hnsw_benchmark.sql` to "
        "rebuild it by hand.",
        "- A single process only ever runs one benchmark at a time (a "
        "module-level lock serializes concurrent calls); running the CLI "
        "and the API's benchmark endpoint at the same time, in two separate "
        "processes, against the same database is not protected by that lock "
        "and can corrupt the measurement — don't do both at once.",
        "",
    ]
    return "\n".join(lines)


def _write_markdown(markdown: str, path: Path = DEFAULT_OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")


def _write_markdown_best_effort(markdown: str) -> None:
    """Write the default docs/benchmark.md, but never let it fail the run.

    The Databricks Apps source tree is read-only in production, so a
    `POST /weather/benchmark` call would otherwise raise here *after* the
    index has already been dropped and rebuilt, turning a successful
    benchmark into a 500. The Markdown is already in the return dict, so the
    API caller loses nothing by this being best-effort — only the CLI's
    convenience file write is at stake, and that keeps working wherever the
    filesystem is actually writable (local dev, CI, the container image).
    """
    try:
        _write_markdown(markdown)
    except OSError as exc:
        logger.warning("Could not write %s: %s (filesystem likely read-only; "
                        "the report is still in the return value)", DEFAULT_OUTPUT_PATH, exc)


def run_benchmark(runs: int = 5, top_k: int = 5, queries: list[str] | None = None) -> dict:
    """Compare exact vs. HNSW-indexed search latency and recall.

    Reports recall two ways — recall_at_k_chunk (headline: compares
    weather_embeddings row ids, the honest measure of index behavior) and
    recall_at_k_document (compares document ids, the more forgiving
    user-facing relevance measure). They can diverge in either direction —
    see _recall_at_k's docstring for both mechanisms — on corpora with
    duplicate chunk_text (common here since NWS reissues identical advisory
    text across zones) or with several chunks per document. duplicate_chunk_
    text_rate is reported alongside them so any gap is explainable rather
    than mysterious. recall_at_k is kept as an alias for recall_at_k_chunk
    for callers built against the single-number shape.

    Raises BenchmarkDisabledError if ENABLE_BENCHMARK is false, and
    InsufficientDataError if weather_embeddings has fewer than MIN_ROWS
    rows. Both are meant to be caught by the API and turned into an
    honest HTTP status rather than a stack trace.

    Only one call runs at a time within this process — see _run_lock. A
    second concurrent call blocks until the first finishes rather than
    interleaving DROP/CREATE INDEX calls with it, which would otherwise let
    one run silently measure the other's un-indexed window as if it were
    the HNSW result.
    """
    settings = get_settings()
    if not settings.enable_benchmark:
        raise BenchmarkDisabledError(
            "Benchmarking is disabled (ENABLE_BENCHMARK=false). Set "
            "ENABLE_BENCHMARK=true to allow this script to drop and rebuild "
            f"{_index_name(settings.embeddings_table)}."
        )
    if runs < 1:
        raise ValueError("runs must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    documents_table = _validate_identifier(settings.documents_table)
    embeddings_table = _validate_identifier(settings.embeddings_table)
    index_name = _index_name(embeddings_table)

    query_list = list(queries) if queries else list(SAMPLE_QUERIES)
    if not query_list:
        raise ValueError("queries must be a non-empty list")

    with _run_lock:
        row_count = _row_count(embeddings_table)
        if row_count < MIN_ROWS:
            raise InsufficientDataError(
                f"'{embeddings_table}' has only {row_count} row(s); at least "
                f"{MIN_ROWS} are needed for a meaningful benchmark. Run sync + "
                "embed first (POST /weather/sync then POST /weather/embed, or "
                "`make sync && make embed`)."
            )

        print(
            f"WARNING: this benchmark drops and rebuilds {index_name} on "
            f"'{embeddings_table}'. Concurrent searches will fall back to a "
            "sequential scan while the index is missing. The index is always "
            "restored before this script exits, including on failure.",
            file=sys.stderr,
        )
        print(f"Running against {row_count} embedded chunks, {len(query_list)} queries, "
              f"{runs} timed run(s) each.", file=sys.stderr)

        print("Embedding queries (once, up front — not part of the timed phases)...", file=sys.stderr)
        query_vecs = {q: to_pgvector(embed_query(q)) for q in query_list}

        dup_rate = _duplicate_chunk_text_rate(embeddings_table)

        started_at = time.perf_counter()
        try:
            print("Phase 1/2: exact baseline (index dropped, seq scan forced)...", file=sys.stderr)
            _drop_index(embeddings_table)
            baseline = _run_phase(
                "baseline (exact, no index)",
                query_vecs,
                top_k,
                runs,
                documents_table,
                embeddings_table,
                setup_sql="SET LOCAL enable_seqscan = on",
            )

            print("Phase 2/2: HNSW indexed...", file=sys.stderr)
            _create_index(embeddings_table)
            indexed = _run_phase(
                "indexed (HNSW)",
                query_vecs,
                top_k,
                runs,
                documents_table,
                embeddings_table,
                setup_sql=None,
            )
        finally:
            # Safety net: recreate the index on every exit path, including
            # exceptions and KeyboardInterrupt. Redundant with the call above on
            # the success path (CREATE INDEX IF NOT EXISTS is a cheap no-op
            # there) but the only thing that matters is that this always runs.
            print("Restoring HNSW index...", file=sys.stderr)
            _create_index(embeddings_table)

        took_ms = (time.perf_counter() - started_at) * 1000
        speedup = baseline.mean / indexed.mean if indexed.mean > 0 else float("inf")
        recall_chunk = _recall_at_k(indexed.top_k_chunk_ids, baseline.top_k_chunk_ids, top_k)
        recall_document = _recall_at_k(indexed.top_k_document_ids, baseline.top_k_document_ids, top_k)

        result = {
            "row_count": row_count,
            "runs": runs,
            "top_k": top_k,
            "queries": len(query_list),  # count, per BenchmarkResponse.queries: int in schemas.py
            "query_texts": query_list,  # the actual query strings, for the Markdown report
            "exact": {"p50_ms": baseline.p50, "p95_ms": baseline.p95, "mean_ms": baseline.mean},
            "indexed": {"p50_ms": indexed.p50, "p95_ms": indexed.p95, "mean_ms": indexed.mean},
            "speedup": speedup,
            "recall_at_k": recall_chunk,  # back-compat alias: the headline (chunk-level) number
            "recall_at_k_chunk": recall_chunk,
            "recall_at_k_document": recall_document,
            "duplicate_chunk_text_rate": dup_rate,
            "took_ms": took_ms,
        }
        markdown = _render_markdown(result)
        print(markdown)
        _write_markdown_best_effort(markdown)
        result["markdown"] = markdown
        return result


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark HNSW-indexed vs. exact search on weather_embeddings."
    )
    parser.add_argument("--runs", type=int, default=5, help="timed runs per query (default: 5)")
    parser.add_argument("--top-k", type=int, default=5, help="results per query (default: 5)")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"where to write the Markdown report (default: {DEFAULT_OUTPUT_PATH})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = run_benchmark(runs=args.runs, top_k=args.top_k)
    except (BenchmarkDisabledError, InsufficientDataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output != DEFAULT_OUTPUT_PATH:
        _write_markdown(result["markdown"], args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
