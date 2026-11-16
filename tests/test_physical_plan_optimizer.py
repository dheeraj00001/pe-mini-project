from unittest.mock import MagicMock
import pytest
from sql_query_planning.catalog.models import (
    BaselinePlanTree,
    ColumnInfo,
    ExecutionPlanNode,
    IndexInfo,
    JoinOperatorInfo,
    ScanMethodInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import (
    BaselineProfile,
    ExecutionTelemetry,
    QueryResult,
)
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer


@pytest.fixture
def test_catalog():
    dept = TableSchema(
        name="departments",
        schema_name="public",
        columns={
            "dept_id": ColumnInfo(name="dept_id", data_type="integer", is_primary_key=True),
            "dept_name": ColumnInfo(name="dept_name", data_type="text"),
        },
        primary_keys=["dept_id"],
        indexes=[
            IndexInfo(
                name="pk_dept",
                table_name="departments",
                columns=["dept_id"],
            )
        ],
    )
    emp = TableSchema(
        name="employees",
        schema_name="public",
        columns={
            "emp_id": ColumnInfo(name="emp_id", data_type="integer", is_primary_key=True),
            "dept_id": ColumnInfo(name="dept_id", data_type="integer"),
            "name": ColumnInfo(name="name", data_type="text"),
        },
        primary_keys=["emp_id"],
        indexes=[
            IndexInfo(
                name="pk_emp",
                table_name="employees",
                columns=["emp_id"],
            ),
            IndexInfo(
                name="idx_emp_dept",
                table_name="employees",
                columns=["dept_id"],
            ),
        ],
    )
    return SchemaCatalog(schemas=["public"], tables={"departments": dept, "employees": emp})


@pytest.fixture
def baseline_profile_fixture():
    raw_plan = {
        "Plan": {
            "Node Type": "Nested Loop",
            "Join Type": "Inner",
            "Plans": [
                {
                    "Node Type": "Seq Scan",
                    "Relation Name": "departments",
                    "Alias": "d",
                    "Actual Total Time": 10.0,
                },
                {
                    "Node Type": "Seq Scan",
                    "Relation Name": "employees",
                    "Alias": "e",
                    "Actual Total Time": 35.0,
                },
            ],
        },
        "Planning Time": 0.5,
        "Execution Time": 46.0,
    }
    telemetry = ExecutionTelemetry(
        actual_total_time_ms=46.0,
        planning_time_ms=0.5,
        shared_hit_blocks=200,
        shared_read_blocks=50,
        plan_json=raw_plan,
    )
    return BaselineProfile(
        sql="SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;",
        execution_time_ms=46.0,
        planning_time_ms=0.5,
        telemetry=telemetry,
    )


def test_optimizer_successful_verified_optimization(test_catalog, baseline_profile_fixture):
    backend = MockGemmaModelBackend(
        responses=[
            "/*+ Leading((d e)) HashJoin(d e) IndexScan(e idx_emp_dept) */"
        ]
    )
    executor = MagicMock(spec=DatabaseExecutor)
    hinted_raw_plan = {
        "Plan": {
            "Node Type": "Hash Join",
            "Join Type": "Inner",
            "Plans": [
                {
                    "Node Type": "Seq Scan",
                    "Relation Name": "departments",
                    "Alias": "d",
                    "Actual Total Time": 1.0,
                },
                {
                    "Node Type": "Hash",
                    "Plans": [
                        {
                            "Node Type": "Index Scan",
                            "Relation Name": "employees",
                            "Alias": "e",
                            "Index Name": "idx_emp_dept",
                            "Actual Total Time": 4.0,
                        }
                    ],
                },
            ],
        },
        "Planning Time": 0.4,
        "Execution Time": 5.5,
    }
    executor.execute.return_value = QueryResult(
        columns=["name", "dept_name"],
        rows=[("Alice", "Engineering")],
        telemetry=ExecutionTelemetry(
            actual_total_time_ms=5.5,
            planning_time_ms=0.4,
            shared_hit_blocks=50,
            shared_read_blocks=5,
            plan_json=hinted_raw_plan,
        ),
    )

    optimizer = PhysicalPlanOptimizer(
        model_backend=backend,
        executor=executor,
    )

    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    result = optimizer.optimize(
        sql=sql,
        catalog=test_catalog,
        baseline_profile=baseline_profile_fixture,
    )

    assert result.is_valid is True
    assert result.is_verified is True
    assert result.clean_hint == "/*+ Leading((d e)) HashJoin(d e) IndexScan(e idx_emp_dept) */"
    assert result.differential_telemetry is not None
    assert result.speedup_ratio is not None
    assert result.speedup_ratio > 1.0
    assert result.differential_telemetry.shared_hit_reduction == 150
    assert result.differential_telemetry.shared_read_reduction == 45


def test_optimizer_pre_execution_rejection(test_catalog, baseline_profile_fixture):
    # LLM hallucinates an invalid alias 'x'
    backend = MockGemmaModelBackend(
        responses=[
            "/*+ HashJoin(e x) */"
        ]
    )
    executor = MagicMock(spec=DatabaseExecutor)
    optimizer = PhysicalPlanOptimizer(
        model_backend=backend,
        executor=executor,
    )

    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    result = optimizer.optimize(
        sql=sql,
        catalog=test_catalog,
        baseline_profile=baseline_profile_fixture,
    )

    assert result.is_valid is False
    assert result.is_verified is False
    assert result.speedup_ratio is None
    assert result.diagnostic_error is not None
    assert "x" in result.diagnostic_error
    # Must NOT call database executor if pre-execution validation failed!
    executor.execute.assert_not_called()


def test_optimizer_detects_ignored_hints(test_catalog, baseline_profile_fixture):
    # LLM requests HashJoin, but executor returns Nested Loop plan
    backend = MockGemmaModelBackend(
        responses=[
            "/*+ HashJoin(e d) */"
        ]
    )
    executor = MagicMock(spec=DatabaseExecutor)
    unhinted_style_plan = {
        "Plan": {
            "Node Type": "Nested Loop",
            "Join Type": "Inner",
            "Plans": [
                {"Node Type": "Seq Scan", "Alias": "d"},
                {"Node Type": "Seq Scan", "Alias": "e"},
            ],
        },
        "Execution Time": 40.0,
    }
    executor.execute.return_value = QueryResult(
        columns=["name", "dept_name"],
        rows=[("Alice", "Engineering")],
        telemetry=ExecutionTelemetry(
            actual_total_time_ms=40.0,
            plan_json=unhinted_style_plan,
        ),
    )

    optimizer = PhysicalPlanOptimizer(
        model_backend=backend,
        executor=executor,
    )

    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    result = optimizer.optimize(
        sql=sql,
        catalog=test_catalog,
        baseline_profile=baseline_profile_fixture,
    )

    assert result.is_valid is True
    assert result.is_verified is False
    assert result.verification_status is not None
    assert result.verification_status.hint_ignored is True
    # Speedup ratio must be rejected!
    assert result.speedup_ratio is None


def test_optimizer_handles_fallback_triggered(test_catalog, baseline_profile_fixture):
    backend = MockGemmaModelBackend(
        responses=[
            "/*+ Leading((d e)) HashJoin(d e) */"
        ]
    )
    executor = MagicMock(spec=DatabaseExecutor)
    executor.execute.return_value = QueryResult(
        columns=["name", "dept_name"],
        rows=[("Alice", "Engineering")],
        telemetry=ExecutionTelemetry(
            actual_total_time_ms=46.0,
            fallback_triggered=True,
        ),
    )

    optimizer = PhysicalPlanOptimizer(
        model_backend=backend,
        executor=executor,
    )

    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    result = optimizer.optimize(
        sql=sql,
        catalog=test_catalog,
        baseline_profile=baseline_profile_fixture,
    )

    assert result.is_valid is True
    assert result.is_verified is False
    assert result.speedup_ratio is None
