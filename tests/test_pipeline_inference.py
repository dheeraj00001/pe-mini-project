import pytest
from pathlib import Path

from sql_query_planning.catalog.models import (
    ColumnInfo,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.executor.models import (
    BaselineProfile,
    ExecutionTelemetry,
    QueryResult,
)
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.generator.semantic_generator import (
    MockModelBackend,
    SemanticSQLGenerator,
)
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    PhysicalPrompt,
    PhysicalPromptExemplar,
)
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer
from sql_query_planning.pipeline.exceptions import PipelineNotReadyError
from sql_query_planning.pipeline.models import (
    PipelineInferenceResult,
    PipelineState,
)
from sql_query_planning.pipeline.pipeline import QueryPlanningPipeline
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate


def _make_catalog() -> SchemaCatalog:
    table = TableSchema(
        name="customers",
        columns={
            "id": ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
            "name": ColumnInfo(name="name", data_type="TEXT"),
            "city": ColumnInfo(name="city", data_type="TEXT"),
        },
        indexes=[
            IndexInfo(name="idx_cust_city", table_name="customers", columns=["city"]),
        ],
    )
    return SchemaCatalog(schemas=["public"], tables={"customers": table})


class MockInferenceExecutor:
    """Mock database executor for testing end-to-end inference."""

    def __init__(self, fallback: bool = False):
        self.fallback = fallback
        self.executed_queries: list[str] = []

    def profile_baseline(self, sql: str) -> BaselineProfile:
        return BaselineProfile(
            sql=sql,
            execution_time_ms=50.0,
            planning_time_ms=1.5,
            telemetry=ExecutionTelemetry(
                actual_total_time_ms=50.0,
                planning_time_ms=1.5,
                plan_json={"Node Type": "Seq Scan", "Relation Name": "customers"},
            ),
        )

    def execute(self, sql: str, hint=None, baseline_profile=None) -> QueryResult:
        full_sql = f"{hint} {sql}" if hint else sql
        self.executed_queries.append(full_sql)

        if self.fallback:
            return QueryResult(
                columns=["id", "name"],
                rows=[(1, "Alice")],
                execution_time_ms=50.0,
                telemetry=ExecutionTelemetry(
                    actual_total_time_ms=50.0,
                    planning_time_ms=1.5,
                    fallback_triggered=True,
                    plan_json={"Node Type": "Seq Scan", "Relation Name": "customers"},
                ),
            )

        return QueryResult(
            columns=["id", "name"],
            rows=[(1, "Alice"), (2, "Bob")],
            execution_time_ms=15.0,
            telemetry=ExecutionTelemetry(
                actual_total_time_ms=15.0,
                planning_time_ms=0.5,
                plan_json={"Node Type": "Index Scan", "Relation Name": "customers", "Index Name": "idx_cust_city"},
            ),
        )


def test_infer_not_ready_raises():
    catalog = _make_catalog()
    pipeline = QueryPlanningPipeline(default_catalog=catalog)

    with pytest.raises(PipelineNotReadyError):
        pipeline.infer(question="List customers in London")


def test_infer_end_to_end_successful(tmp_path: Path):
    catalog = _make_catalog()
    mock_executor = MockInferenceExecutor(fallback=False)

    generator_backend = MockModelBackend(
        responses=["SELECT id, name FROM customers WHERE city = 'London';"]
    )
    semantic_gen = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=mock_executor,
    )

    phys_backend = MockGemmaModelBackend(
        responses=["/*+ IndexScan(customers) */"]
    )
    physical_opt = PhysicalPlanOptimizer(
        model_backend=phys_backend,
        executor=mock_executor,
    )

    trace_file = tmp_path / "inference_trace.jsonl"
    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        physical_optimizer=physical_opt,
        executor=mock_executor,
        default_catalog=catalog,
        trace_file=trace_file,
    )

    # Setup frozen prompts
    p_sql = PromptCandidate(
        id="psql-001",
        operational_directives="Rules for SQL.",
        phase=OptimizationPhase.SEMANTIC,
    )
    p_qo = PromptCandidate(
        id="pqo-001",
        operational_directives="Rules for pg_hint_plan.",
        phase=OptimizationPhase.PHYSICAL,
    )
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)
    pipeline.state_machine.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)
    pipeline.state_machine.freeze_physical_prompt(p_qo)
    pipeline.state_machine.transition_to(PipelineState.READY_FOR_INFERENCE)

    res = pipeline.infer(question="List customers in London")

    assert isinstance(res, PipelineInferenceResult)
    assert res.question == "List customers in London"
    assert "SELECT id, name FROM customers" in res.generated_sql
    assert res.clean_hint == "/*+ IndexScan(customers) */"
    assert res.is_valid_syntax
    assert res.is_valid_hint
    assert res.is_executable
    assert not res.fallback_triggered
    assert res.columns == ["id", "name"]
    assert len(res.rows) == 2
    assert res.row_count == 2
    assert res.execution_time_ms == 15.0
    assert res.speedup_ratio is not None
    assert res.speedup_ratio > 1.0

    # Trace file should have inference event
    assert trace_file.exists()


def test_infer_with_fallback_triggered(tmp_path: Path):
    catalog = _make_catalog()
    mock_executor = MockInferenceExecutor(fallback=True)

    generator_backend = MockModelBackend(
        responses=["SELECT id, name FROM customers;"]
    )
    semantic_gen = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=mock_executor,
    )

    phys_backend = MockGemmaModelBackend(
        responses=["/*+ IndexScan(customers) */"]
    )
    physical_opt = PhysicalPlanOptimizer(
        model_backend=phys_backend,
        executor=mock_executor,
    )

    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        physical_optimizer=physical_opt,
        executor=mock_executor,
        default_catalog=catalog,
    )

    p_sql = PromptCandidate(
        id="psql-001",
        operational_directives="Rules for SQL.",
        phase=OptimizationPhase.SEMANTIC,
    )
    p_qo = PromptCandidate(
        id="pqo-001",
        operational_directives="Rules for hints.",
        phase=OptimizationPhase.PHYSICAL,
    )
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)
    pipeline.state_machine.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)
    pipeline.state_machine.freeze_physical_prompt(p_qo)
    pipeline.state_machine.transition_to(PipelineState.READY_FOR_INFERENCE)

    res = pipeline.infer(question="All customers")
    assert res.fallback_triggered
    assert res.columns == ["id", "name"]
    assert len(res.rows) == 1


def test_infer_semantic_only_mode():
    catalog = _make_catalog()
    mock_executor = MockInferenceExecutor(fallback=False)

    generator_backend = MockModelBackend(
        responses=["SELECT id, name FROM customers;"]
    )
    semantic_gen = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=mock_executor,
    )

    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        executor=mock_executor,
        default_catalog=catalog,
    )

    p_sql = PromptCandidate(
        id="psql-001",
        operational_directives="Rules for SQL.",
        phase=OptimizationPhase.SEMANTIC,
    )
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)
    pipeline.state_machine.transition_to(PipelineState.READY_FOR_INFERENCE)

    # Physical prompt is None -> unhinted execution
    res = pipeline.infer(question="All customers", use_hints=False)
    assert res.is_executable
    assert res.clean_hint is None
    assert len(res.rows) == 2
