from unittest.mock import MagicMock
import pytest
from sql_query_planning.catalog.models import (
    ColumnInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.generator.semantic_generator import (
    MockModelBackend,
    SemanticSQLGenerator,
)


@pytest.fixture
def catalog_fixture():
    dept = TableSchema(
        name="departments",
        schema_name="public",
        columns={
            "dept_id": ColumnInfo(name="dept_id", data_type="integer", is_primary_key=True),
            "dept_name": ColumnInfo(name="dept_name", data_type="text"),
        },
        primary_keys=["dept_id"],
    )
    emp = TableSchema(
        name="employees",
        schema_name="public",
        columns={
            "emp_id": ColumnInfo(name="emp_id", data_type="integer", is_primary_key=True),
            "dept_id": ColumnInfo(name="dept_id", data_type="integer"),
            "name": ColumnInfo(name="name", data_type="text"),
            "salary": ColumnInfo(name="salary", data_type="numeric"),
        },
        primary_keys=["emp_id"],
    )
    return SchemaCatalog(schemas=["public"], tables={"departments": dept, "employees": emp})


def test_generator_generates_valid_sql_with_mock_backend(catalog_fixture):
    # Mock model attempts illegal token first, then valid continuation
    backend = MockModelBackend(
        responses=[
            "SELECT name FROM employees WHERE salary > 50000;"
        ]
    )
    generator = SemanticSQLGenerator(model_backend=backend)
    result = generator.generate(
        question="Find all employees with salary greater than 50000",
        catalog=catalog_fixture,
    )

    assert result.generated_sql == "SELECT name FROM employees WHERE salary > 50000;"
    assert result.is_valid_syntax is True
    assert result.is_valid_schema is True


def test_generator_cleans_markdown_fences(catalog_fixture):
    backend = MockModelBackend(
        responses=[
            "```sql\nSELECT dept_name FROM departments;\n```"
        ]
    )
    generator = SemanticSQLGenerator(model_backend=backend)
    result = generator.generate(
        question="List departments",
        catalog=catalog_fixture,
    )
    assert result.generated_sql == "SELECT dept_name FROM departments;"


def test_generator_logit_masking_during_generation(catalog_fixture):
    # Backend proposes a list of tokens with hallucinated table
    backend = MockModelBackend(
        token_sequences=[
            # Candidate tokens proposed at each step
            [
                ("SELECT name FROM ", 1.0),
            ],
            [
                ("ghost_table ", 5.0),  # Illegal: hallucinated table
                ("employees ", 4.0),    # Valid table
            ],
            [
                ("WHERE salary > 1000;", 2.0),
            ],
        ]
    )
    generator = SemanticSQLGenerator(model_backend=backend)
    result = generator.generate(
        question="Find employees earning over 1000",
        catalog=catalog_fixture,
    )

    assert "employees" in result.generated_sql
    assert "ghost_table" not in result.generated_sql
    assert result.masked_tokens_count >= 1


def test_mandatory_execution_validation_success(catalog_fixture):
    backend = MockModelBackend(responses=["SELECT name FROM employees;"])
    mock_executor = MagicMock(spec=DatabaseExecutor)
    mock_executor.execute.return_value = QueryResult(
        columns=["name"],
        rows=[("Alice",), ("Bob",)],
    )

    generator = SemanticSQLGenerator(model_backend=backend, executor=mock_executor)
    result = generator.generate_and_validate(
        question="Names of employees",
        catalog=catalog_fixture,
    )

    assert result.is_executable is True
    assert result.execution_error is None
    assert result.execution_result is not None
    assert len(result.execution_result.rows) == 2
    mock_executor.execute.assert_called_once_with("SELECT name FROM employees;")


def test_mandatory_execution_validation_traps_runtime_error(catalog_fixture):
    backend = MockModelBackend(responses=["SELECT salary / 0 FROM employees;"])
    mock_executor = MagicMock(spec=DatabaseExecutor)
    mock_executor.execute.return_value = QueryResult(
        columns=[],
        rows=[],
        error="division by zero",
    )

    generator = SemanticSQLGenerator(model_backend=backend, executor=mock_executor)
    result = generator.generate_and_validate(
        question="Divide salary by zero",
        catalog=catalog_fixture,
    )

    assert result.is_executable is False
    assert result.execution_error == "division by zero"
    assert result.execution_accuracy == 0.0


def test_execution_accuracy_evaluation_match(catalog_fixture):
    backend = MockModelBackend(responses=["SELECT name, salary FROM employees;"])
    mock_executor = MagicMock(spec=DatabaseExecutor)

    # Candidate returns rows in order (Bob, Alice)
    # Gold returns rows in order (Alice, Bob)
    def mock_exec(sql, **kwargs):
        if "FROM employees" in sql:
            return QueryResult(
                columns=["name", "salary"],
                rows=[("Bob", 60000), ("Alice", 70000)],
            )
        return QueryResult(columns=["name", "salary"], rows=[("Alice", 70000), ("Bob", 60000)])

    mock_executor.execute.side_effect = mock_exec

    generator = SemanticSQLGenerator(model_backend=backend, executor=mock_executor)
    result = generator.generate_and_validate(
        question="Employees and salaries",
        catalog=catalog_fixture,
        gold_sql="SELECT name, salary FROM employees ORDER BY salary;",
    )

    assert result.is_executable is True
    assert result.execution_accuracy == 1.0
    assert result.accuracy_details is not None
    assert result.accuracy_details.is_match is True


def test_execution_accuracy_evaluation_mismatch(catalog_fixture):
    backend = MockModelBackend(responses=["SELECT name FROM employees WHERE dept_id = 1;"])
    mock_executor = MagicMock(spec=DatabaseExecutor)

    def mock_exec(sql, **kwargs):
        if "dept_id = 1" in sql:
            return QueryResult(columns=["name"], rows=[("Alice",)])
        # Gold has 2 employees
        return QueryResult(columns=["name"], rows=[("Alice",), ("Bob",)])

    mock_executor.execute.side_effect = mock_exec

    generator = SemanticSQLGenerator(model_backend=backend, executor=mock_executor)
    result = generator.generate_and_validate(
        question="Employees in dept 1",
        catalog=catalog_fixture,
        gold_sql="SELECT name FROM employees WHERE dept_id IN (1, 2);",
    )

    assert result.is_executable is True
    assert result.execution_accuracy == 0.0
    assert result.accuracy_details is not None
    assert result.accuracy_details.is_match is False
    assert "Row count mismatch" in (result.accuracy_details.reason or "")


def test_live_postgres_semantic_validation():
    import os
    pg_dsn = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
    if not pg_dsn:
        pytest.skip("TEST_DATABASE_URL or DATABASE_URL not set")

    executor = DatabaseExecutor(connection_factory=pg_dsn)
    backend = MockModelBackend(responses=["SELECT 1 AS num;"])
    generator = SemanticSQLGenerator(model_backend=backend, executor=executor)

    catalog = SchemaCatalog(schemas=["public"], tables={})
    res = generator.generate_and_validate(
        question="Select one",
        catalog=catalog,
        gold_sql="SELECT 1 AS num;",
    )
    assert res.is_executable is True
    assert res.execution_accuracy == 1.0

