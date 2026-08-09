#!/usr/bin/env bash
# Local cron alternative to the Databricks Job
# (resources/sync_weather_embeddings_job.yml). Runs a harvest
# (NWS -> weather_documents) followed by an embedding pass
# (weather_documents -> weather_embeddings), logs with timestamps, and exits
# non-zero on failure so cron mails you when something breaks.
#
# Suggested crontab line (every 30 minutes, alerts move fast):
#   */30 * * * * /path/to/repo/scripts/cron_sync.sh >> /path/to/repo/logs/cron_sync.log 2>&1

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_DIR/.venv}"

log() {
  printf '%s %s\n' "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" "$1"
}

cd "$REPO_DIR"

if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  log "ERROR venv not found at $VENV_DIR"
  exit 1
fi

log "INFO starting weather harvest"
if ! python -c "
import sys

import weather_client
from settings import get_settings

settings = get_settings()
result = weather_client.harvest(settings.default_location_list, limit=50)
written = weather_client.upsert_documents(result.documents)
print(f'harvested={len(result.documents)} written={written} errors={len(result.errors)} by_source_type={result.by_source_type}')
if result.errors:
    print(f'errors: {result.errors}', file=sys.stderr)
"; then
  log "ERROR harvest failed"
  exit 1
fi
log "INFO harvest complete"

log "INFO starting embedding pass"
if ! python ingest_weather_embeddings.py; then
  log "ERROR embedding pass failed"
  exit 1
fi
log "INFO embedding pass complete"

log "INFO cron_sync.sh finished successfully"
