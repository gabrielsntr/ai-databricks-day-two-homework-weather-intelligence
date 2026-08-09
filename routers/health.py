"""Liveness and readiness endpoints.

/healthz never touches the database or the embedding model — it must stay
up even when both are down, so a load balancer can tell the process is
alive at all. /readyz checks both and reports 503 with an `issues` list
when either is unavailable.
"""


from fastapi import APIRouter, Response

import embeddings
import lakebase
from settings import get_settings

router = APIRouter()

# Identifier validation lives in lakebase so there is exactly one
# implementation. It used to be copy-pasted into four modules, and that is
# precisely how two interpolation sites ended up with no validation at all
# until a security review found them.
_validate_identifier = lakebase.validate_identifier


@router.get("/healthz")
async def healthz() -> dict:
    """Liveness probe. Deliberately does no I/O."""
    return {"status": "ok"}


@router.get("/readyz")
def readyz(response: Response) -> dict:
    """Readiness probe: checks the database and the embedding model. Blocking
    (DB + model access), so this handler is `def`, not `async def`."""
    issues: list[str] = []
    settings = get_settings()

    database_ok = False
    try:
        database_ok = lakebase.healthcheck()
    except Exception as exc:  # noqa: BLE001
        issues.append(f"database: {exc}")
    if not database_ok and not issues:
        issues.append("database: not reachable")

    embedding_model_ok = False
    try:
        embeddings.get_model()
        embedding_model_ok = True
    except Exception as exc:  # noqa: BLE001
        issues.append(f"embedding_model: {exc}")

    documents = 0
    chunks = 0
    if database_ok:
        try:
            documents_table = _validate_identifier(settings.documents_table)
            embeddings_table = _validate_identifier(settings.embeddings_table)
            documents = lakebase.run_query(f"SELECT COUNT(*) AS n FROM {documents_table}")[0]["n"]
            chunks = lakebase.run_query(f"SELECT COUNT(*) AS n FROM {embeddings_table}")[0]["n"]
        except Exception as exc:  # noqa: BLE001
            issues.append(f"counts: {exc}")

    ready = database_ok and embedding_model_ok
    response.status_code = 200 if ready else 503

    return {
        "status": "ok" if ready else "degraded",
        "database": database_ok,
        "embedding_model": embedding_model_ok,
        "documents": documents,
        "chunks": chunks,
        "issues": issues,
    }
