-- Setup script for weather_documents table
-- Run this manually in your Lakebase Postgres database before running the
-- ingestion pipeline. app.py / lakebase.ensure_schema() also creates this
-- table automatically on startup (AUTO_CREATE_TABLES=true) - use this file
-- for manual setup, review, or environments where auto-create is disabled.

CREATE TABLE IF NOT EXISTS weather_documents (
    id             TEXT PRIMARY KEY,
    location       TEXT NOT NULL,
    latitude       DOUBLE PRECISION,
    longitude      DOUBLE PRECISION,
    state          TEXT,
    office         TEXT,
    source_type    TEXT NOT NULL,   -- 'alert' | 'forecast' | 'discussion' (no CHECK - see sql/README.md)
    event          TEXT,
    headline       TEXT,
    narrative_text TEXT NOT NULL,
    severity       TEXT,
    urgency        TEXT,
    certainty      TEXT,
    issued_at      TIMESTAMPTZ,
    effective_at   TIMESTAMPTZ,
    expires_at     TIMESTAMPTZ,
    payload        JSONB NOT NULL,
    content_hash   TEXT NOT NULL,
    synced_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_weather_documents_source_type ON weather_documents (source_type);
CREATE INDEX IF NOT EXISTS idx_weather_documents_location    ON weather_documents (location);
CREATE INDEX IF NOT EXISTS idx_weather_documents_issued_at   ON weather_documents (issued_at DESC);

-- Verify the table was created
SELECT
    table_name,
    column_name,
    data_type
FROM information_schema.columns
WHERE table_name = 'weather_documents'
ORDER BY ordinal_position;
