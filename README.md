# Weather Intelligence

A FastAPI service that harvests alerts, forecasts, and forecast discussions
from the National Weather Service, embeds them into Postgres/pgvector on
Lakebase, and serves semantic search over them. See
[README_WEATHER.md](README_WEATHER.md) for the data source rationale, schema,
setup instructions, endpoint reference, and known limitations.
