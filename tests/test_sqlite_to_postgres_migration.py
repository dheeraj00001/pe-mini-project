import sqlite3
import tempfile
from pathlib import Path
import pytest
from unittest.mock import MagicMock
from sql_query_planning.executor.migration import SQLiteToPostgresMigrator, MigrationReport

@pytest.fixture
def sample_sqlite_db(tmp_path: Path):
    db_file = tmp_path / "test_benchmark.sqlite"
    conn = sqlite3.connect(db_file)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            dept_name TEXT NOT NULL,
            budget REAL
        );
    """)
    cur.execute("""
        CREATE TABLE employees (
            emp_id INTEGER PRIMARY KEY,
            emp_name TEXT NOT NULL,
            salary NUMERIC,
            dept_id INTEGER,
            FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
        );
    """)
    cur.execute("CREATE INDEX idx_emp_dept ON employees(dept_id);")

    # Insert rows
    cur.executemany(
        "INSERT INTO departments VALUES (?, ?, ?);",
        [(1, "Engineering", 500000.0), (2, "Sales", 200000.0)],
    )
    cur.executemany(
        "INSERT INTO employees VALUES (?, ?, ?, ?);",
        [
            (101, "Alice", 120000.0, 1),
            (102, "Bob", 110000.0, 1),
            (103, "Charlie", 95000.0, 2),
        ],
    )
    conn.commit()
    conn.close()
    return db_file


class MockPostgresTarget:
    def __init__(self):
        self.tables = {}
        self.schemas = set()
        self.executed_statements = []

    def cursor(self):
        return MockPostgresCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockPostgresCursor:
    def __init__(self, target: MockPostgresTarget):
        self.target = target
        self.last_query = ""

    def execute(self, query, params=None):
        self.last_query = query
        self.target.executed_statements.append((query, params))

        q_lower = query.lower()
        if "create schema if not exists" in q_lower:
            parts = query.split()
            schema_name = parts[-1].rstrip(";")
            self.target.schemas.add(schema_name)
        elif "create table" in q_lower:
            # Table created
            pass
        elif "insert into" in q_lower and params:
            # extract table name
            words = query.split()
            table_token = words[2].split("(")[0]
            if table_token not in self.target.tables:
                self.target.tables[table_token] = []
            self.target.tables[table_token].append(params)
        return self

    def executemany(self, query, params_list):
        self.last_query = query
        words = query.split()
        table_token = words[2].split("(")[0]
        if table_token not in self.target.tables:
            self.target.tables[table_token] = []
        for p in params_list:
            self.target.tables[table_token].append(p)
            self.target.executed_statements.append((query, p))
        return self

    def fetchone(self):
        q_lower = self.last_query.lower()
        if "count(*)" in q_lower:
            words = self.last_query.split()
            # SELECT COUNT(*) FROM schema.table;
            from_idx = [i for i, w in enumerate(words) if w.lower() == "from"][0]
            table_token = words[from_idx + 1].rstrip(";")
            count = len(self.target.tables.get(table_token, []))
            return (count,)
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def test_sqlite_to_postgres_migration(sample_sqlite_db: Path):
    mock_pg = MockPostgresTarget()
    migrator = SQLiteToPostgresMigrator()

    report = migrator.migrate(
        sqlite_path=sample_sqlite_db,
        target_schema="benchmark_spider",
        pg_conn=mock_pg,
    )

    assert isinstance(report, MigrationReport)
    assert report.is_verified is True
    assert "benchmark_spider" in mock_pg.schemas
    assert sorted(report.tables_migrated) == ["departments", "employees"]
    assert report.row_counts["departments"] == 2
    assert report.row_counts["employees"] == 3
    assert len(report.errors) == 0


def test_sqlite_type_mapping():
    migrator = SQLiteToPostgresMigrator()
    assert migrator.map_sqlite_type_to_postgres("INTEGER") == "INTEGER"
    assert migrator.map_sqlite_type_to_postgres("VARCHAR(255)") == "TEXT"
    assert migrator.map_sqlite_type_to_postgres("REAL") == "DOUBLE PRECISION"
    assert migrator.map_sqlite_type_to_postgres("NUMERIC") == "NUMERIC"
    assert migrator.map_sqlite_type_to_postgres("BLOB") == "BYTEA"
    assert migrator.map_sqlite_type_to_postgres("") == "TEXT"
