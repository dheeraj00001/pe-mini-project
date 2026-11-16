import os
import pytest
import psycopg
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import QueryResult

PG_DSN = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")

@pytest.mark.skipif(not PG_DSN, reason="TEST_DATABASE_URL or DATABASE_URL environment variable not configured")
def test_live_postgres_read_only_and_timeout():
    """Integration test executed when a live PostgreSQL instance is provided."""
    executor = DatabaseExecutor(connection_factory=PG_DSN, max_timeout_ms=5000.0)

    # Simple SELECT
    res = executor.execute("SELECT 1 AS num, 'hello' AS greeting;")
    assert res.error is None
    assert res.rows == [(1, "hello")]
    assert res.columns == ["num", "greeting"]

    # Mutation rejection under READ ONLY
    mut_res = executor.execute("CREATE TEMP TABLE t_temp (id INT);")
    assert mut_res.error is not None
    assert "read-only" in mut_res.error.lower()
