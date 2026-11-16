import pytest
from unittest.mock import MagicMock
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import BaselineProfile, ExecutionTelemetry

class MockCursorWithExplain:
    def __init__(self, explain_payload=None, rows=None, description=None):
        self.explain_payload = explain_payload or [
            {
                "Plan": {
                    "Node Type": "Seq Scan",
                    "Relation Name": "large_table",
                    "Actual Total Time": 100.0,
                    "Actual Rows": 1000,
                    "Actual Loops": 1,
                    "Shared Hit Blocks": 50,
                    "Shared Read Blocks": 10,
                },
                "Planning Time": 2.5,
                "Execution Time": 105.0,
            }
        ]
        self.rows = rows or [(1, "res")]
        self.description = description or [MagicMock(name="col")]
        self.executed_statements = []

    def execute(self, query, params=None):
        self.executed_statements.append(query)
        return self

    def fetchall(self):
        # If the query is an EXPLAIN query, return the explain payload as json string or object
        if any("EXPLAIN" in stmt for stmt in self.executed_statements[-1:]):
            return [(self.explain_payload,)]
        return self.rows

    def fetchone(self):
        if any("EXPLAIN" in stmt for stmt in self.executed_statements[-1:]):
            return (self.explain_payload,)
        return self.rows[0] if self.rows else None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockConnWithExplain:
    def __init__(self, cursor_instance=None):
        self.cursor_instance = cursor_instance or MockCursorWithExplain()
        self.rolled_back = False

    def cursor(self):
        return self.cursor_instance

    def rollback(self):
        self.rolled_back = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def test_compute_adaptive_timeout():
    # Formula: min(1.2 * default_time_ms, max_timeout_ms)
    # Default time 100.0 ms -> 1.2 * 100.0 = 120.0 ms
    assert DatabaseExecutor.compute_adaptive_timeout(100.0, 30000.0) == 120.0

    # Default time 30,000.0 ms -> 1.2 * 30000 = 36000 ms, capped at max_timeout (30000.0)
    assert DatabaseExecutor.compute_adaptive_timeout(30000.0, 30000.0) == 30000.0

    # Small default time (e.g. 0.5 ms -> 1.2 * 0.5 = 0.6 ms)
    assert DatabaseExecutor.compute_adaptive_timeout(0.5, 5000.0) == 0.6


def test_profile_baseline_executes_explain_and_records_profile():
    mock_cur = MockCursorWithExplain()
    mock_conn = MockConnWithExplain(cursor_instance=mock_cur)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn)

    sql = "SELECT * FROM large_table WHERE val > 10;"
    baseline = executor.profile_baseline(sql)

    assert isinstance(baseline, BaselineProfile)
    assert baseline.sql == sql
    assert baseline.execution_time_ms == 105.0
    assert baseline.planning_time_ms == 2.5
    assert baseline.telemetry.shared_hit_blocks == 50
    assert baseline.telemetry.shared_read_blocks == 10
    # Must run EXPLAIN inside read-only transaction and rollback
    assert any("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)" in stmt for stmt in mock_cur.executed_statements)
    assert mock_conn.rolled_back is True


def test_execute_with_baseline_enforces_statement_timeout():
    mock_cur = MockCursorWithExplain()
    mock_conn = MockConnWithExplain(cursor_instance=mock_cur)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn, max_timeout_ms=1000.0)

    sql = "SELECT * FROM large_table WHERE val > 10;"
    baseline = BaselineProfile(
        sql=sql,
        execution_time_ms=100.0,
        planning_time_ms=2.0,
        telemetry=ExecutionTelemetry(actual_total_time_ms=100.0, planning_time_ms=2.0),
    )

    result = executor.execute(sql, hint="HashJoin(large_table)", baseline_profile=baseline)

    # 1.2 * 100.0 = 120.0 ms (rounded/formatted into integer or float ms)
    # The statements should contain SET LOCAL statement_timeout = 120 or '120ms'
    timeout_stmt = [s for s in mock_cur.executed_statements if "statement_timeout" in s]
    assert len(timeout_stmt) == 1
    assert "120" in timeout_stmt[0]
    assert result.telemetry.timeout_ms == 120.0
