import os
import pytest
import psycopg
from sql_query_planning.catalog import CatalogContextSerializer, CatalogReflector

PG_DSN = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")


@pytest.mark.skipif(not PG_DSN, reason="TEST_DATABASE_URL or DATABASE_URL environment variable not configured")
def test_live_postgres_catalog_reflection_and_explain():
    """Live integration test verifying catalog reflection and explain plan extraction on real PostgreSQL."""
    test_schema = "test_catalog_integration"

    with psycopg.connect(PG_DSN) as conn:
        with conn.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {test_schema} CASCADE;")
            cur.execute(f"CREATE SCHEMA {test_schema};")
            cur.execute(f"""
            CREATE TABLE {test_schema}.departments (
                dept_id SERIAL PRIMARY KEY,
                dept_name TEXT NOT NULL
            );
            """)
            cur.execute(f"""
            CREATE TABLE {test_schema}.employees (
                emp_id SERIAL PRIMARY KEY,
                emp_name TEXT NOT NULL,
                dept_id INT REFERENCES {test_schema}.departments(dept_id),
                salary NUMERIC(10, 2) CHECK (salary > 0)
            );
            """)
            cur.execute(f"CREATE INDEX idx_emp_dept ON {test_schema}.employees USING btree (dept_id);")
            cur.execute(f"CREATE INDEX idx_emp_salary ON {test_schema}.employees USING btree (salary);")

            # Seed data and analyze
            cur.execute(f"INSERT INTO {test_schema}.departments (dept_name) VALUES ('Engineering'), ('HR');")
            cur.execute(f"""
            INSERT INTO {test_schema}.employees (emp_name, dept_id, salary) VALUES
            ('Alice', 1, 100000.00),
            ('Bob', 1, 95000.00),
            ('Charlie', 2, 70000.00);
            """)
            cur.execute(f"ANALYZE {test_schema}.departments;")
            cur.execute(f"ANALYZE {test_schema}.employees;")
            conn.commit()

        try:
            serializer = CatalogContextSerializer(
                connection_factory=PG_DSN,
                default_schemas=[test_schema],
            )

            # Reflect catalog
            catalog = serializer.reflect(schemas=[test_schema])
            assert f"{test_schema}.departments" in catalog.tables
            assert f"{test_schema}.employees" in catalog.tables

            emp_table = catalog.get_table("employees", schema_name=test_schema)
            assert emp_table is not None
            assert emp_table.primary_keys == ["emp_id"]
            assert len(emp_table.foreign_keys) == 1
            assert emp_table.foreign_keys[0].referenced_table == "departments"
            assert len(emp_table.check_constraints) == 1
            assert "salary > 0" in emp_table.check_constraints[0].expression

            # Indexes
            emp_indexes = [idx.name for idx in emp_table.indexes]
            assert "idx_emp_dept" in emp_indexes
            assert "idx_emp_salary" in emp_indexes

            # Explain plan on join
            query = f"SELECT e.emp_name, d.dept_name FROM {test_schema}.employees e JOIN {test_schema}.departments d ON e.dept_id = d.dept_id WHERE e.salary > 80000;"
            plan_tree = serializer.extract_baseline_plan(query)
            assert plan_tree.total_cost > 0.0
            assert "employees" in plan_tree.scan_methods or "e" in plan_tree.scan_methods

            # Serialized contexts
            semantic_ctx = serializer.serialize_semantic_context(schemas=[test_schema])
            assert f"Table: {test_schema}.employees" in semantic_ctx
            assert "FOREIGN KEY" in semantic_ctx or "-> departments" in semantic_ctx

            physical_ctx = serializer.serialize_physical_context(sql=query, schemas=[test_schema])
            assert "### Available Indexes" in physical_ctx
            assert "idx_emp_salary" in physical_ctx
            assert "### Baseline Execution Plan" in physical_ctx

        finally:
            with conn.cursor() as cur:
                cur.execute(f"DROP SCHEMA IF EXISTS {test_schema} CASCADE;")
                conn.commit()
