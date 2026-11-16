import pytest
from unittest.mock import MagicMock, call
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import QueryResult

class MockCursor:
    def __init__(self, description=None, rows=None):
        self.description = description or [MagicMock(name="col1"), MagicMock(name="col2")]
        self.description[0].name = "id"
        self.description[1].name = "val"
        self.rows = rows or [(1, "alpha"), (2, "beta")]
        self.executed_statements = []

    def execute(self, query, params=None):
        self.executed_statements.append(query)
        if "FAIL_MUTATION" in query:
            raise RuntimeError("ERROR: cannot execute INSERT in a read-only transaction")
        return self

    def fetchall(self):
        return self.rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockConnection:
    def __init__(self, cursor_instance=None):
        self.cursor_instance = cursor_instance or MockCursor()
        self.rolled_back = False
        self.committed = False

    def cursor(self):
        return self.cursor_instance

    def rollback(self):
        self.rolled_back = True

    def commit(self):
        self.committed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def test_execute_enforces_read_only_transaction_and_mandatory_rollback():
    mock_cursor = MockCursor()
    mock_conn = MockConnection(cursor_instance=mock_cursor)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn)

    query = "SELECT id, val FROM items WHERE id > 0;"
    result = executor.execute(query)

    assert isinstance(result, QueryResult)
    assert result.error is None
    assert result.columns == ["id", "val"]
    assert result.rows == [(1, "alpha"), (2, "beta")]

    # Verification of read-only transaction and rollback
    assert any("SET TRANSACTION READ ONLY" in stmt for stmt in mock_cursor.executed_statements)
    assert mock_conn.rolled_back is True
    assert mock_conn.committed is False


def test_execute_rolls_back_and_captures_error_on_mutation_or_failure():
    mock_cursor = MockCursor()
    mock_conn = MockConnection(cursor_instance=mock_cursor)
    executor = DatabaseExecutor(connection_factory=lambda: mock_conn)

    failing_query = "INSERT INTO items VALUES (3, 'gamma'); -- FAIL_MUTATION"
    result = executor.execute(failing_query)

    assert result.error is not None
    assert "cannot execute INSERT in a read-only transaction" in result.error
    assert mock_conn.rolled_back is True
    assert mock_conn.committed is False
