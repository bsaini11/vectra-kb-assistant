"""Postgres + pgvector connection helper.

Uses DB_URL if set (e.g. the pgvector/pgvector Docker image). Otherwise starts an
embedded Postgres with pgvector via `pgserver` -- same SQL, no Docker needed.
"""
import psycopg
from pgvector.psycopg import register_vector

import config

_db_url: str | None = None


def get_db_url() -> str:
    global _db_url
    if _db_url is None:
        if config.DB_URL:
            _db_url = config.DB_URL
        else:
            import pgserver  # local fallback; keeps running between calls
            _db_url = pgserver.get_server(config.PGDATA, cleanup_mode=None).get_uri()
    return _db_url


def connect() -> psycopg.Connection:
    """Open a connection with the vector extension enabled and registered."""
    conn = psycopg.connect(get_db_url(), autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)  # lets us pass numpy arrays as `vector` values
    return conn
