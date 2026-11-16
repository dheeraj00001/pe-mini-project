import pytest
from unittest.mock import MagicMock
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import BaselineProfile, ExecutionTelemetry, QueryResult

class MockCursorWithFallback:
    def __init__(self):
        self.executed_statements = []
        self.current_query = None

    def execute(self, query, params=None):
        self.executed_statements.append(query)
        self.current_query = query
        # If query contains a hint and is marked to simulate timeout
        if "/*+" in query and "SIMULATE_TIMEOUT" in query:
            raise RuntimeError("canceling statement due to statement timeout")
        # If query contains a hint and is marked to simulate planner/execution error
        if "/*+" in query and "SIMULATE_HINT_ERROR" in query:
            raise RuntimeError("ERROR: unrecognized hint keyword")
        return self

    @property
    def description(self):
        col1 = MagicMock()
        col1.name = "id"
        col2 = MagicMock()
        col2.name = "name"
        return [col1, col2]

    def fetchall(self):
        if "/*+" in self.current_query:
            return [(99, "hinted_result")]
        return [(1, "baseline_result")]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockConnWithFallback:
    def __init__(self, cursor_instance=None):
        self.cursor_instance = cursor_instance or MockCursorWithFallback()
        self.rollback_count = 0

    def cursor(self):
        return self.cursor_instance

    def rollback(self):
        self.rollback_count += 1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def test_hinted_query_timeout_triggers_automatic_baseline_fallback():
    mock_cur = MockCursorWithFallback()
    mock_conn = MockConnWithFallback(cursor_instance=mock_cur)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn, max_timeout_ms=5000.0)

    sql = "SELECT id, name FROM users WHERE active = true; -- SIMULATE_TIMEOUT"
    baseline = BaselineProfile(
        sql=sql,
        execution_time_ms=50.0,
        planning_time_ms=1.0,
        telemetry=ExecutionTelemetry(actual_total_time_ms=50.0, planning_time_ms=1.0),
    )

    result = executor.execute(sql, hint="Leading((users))", baseline_profile=baseline)

    # Must return baseline results
    assert result.rows == [(1, "baseline_result")]
    assert result.columns == ["id", "name"]
    assert result.telemetry.fallback_triggered is True
    assert result.telemetry.timeout_ms == 60.0  # 1.2 * 50.0
    # Verified rollback happened after timeout before running baseline
    assert mock_conn.rollback_count >= 2  # one after failed hinted, one after baseline


def test_hinted_query_error_triggers_automatic_baseline_fallback():
    mock_cur = MockCursorWithFallback()
    mock_conn = MockConnWithFallback(cursor_instance=mock_cur)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn)

    sql = "SELECT id, name FROM users WHERE active = true; -- SIMULATE_HINT_ERROR"
    result = executor.execute(sql, hint="InvalidHintSyntax()")

    assert result.rows == [(1, "baseline_result")]
    assert result.columns == ["id", "name"]
    assert result.telemetry.fallback_triggered is True
    assert mock_conn.rollback_count >= 2


def test_successful_hinted_query_does_not_trigger_fallback():
    mock_cur = MockCursorWithFallback()
    mock_conn = MockConnWithFallback(cursor_instance=mock_cur)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn)

    sql = "SELECT id, name FROM users WHERE active = true;"
    result = executor.execute(sql, hint="HashJoin(users)")

    assert result.rows == [(99, "hinted_result")]
    assert result.telemetry.fallback_triggered is False
