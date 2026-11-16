import pytest
from pathlib import Path

from sql_query_planning.catalog.models import (
    ColumnInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.executor.models import (
    BaselineProfile,
    ExecutionTelemetry,
    QueryResult,
)
from sql_query_planning.generator.semantic_generator import (
    MockModelBackend,
    SemanticSQLGenerator,
)
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer
from sql_query_planning.pipeline.exceptions import (
    InvalidStateTransitionError,
    PipelineError,
    PipelineNotReadyError,
    PromptFreezingError,
)
from sql_query_planning.pipeline.models import (
    PipelineState,
    TrainingInstance,
)
from sql_query_planning.pipeline.pipeline import QueryPlanningPipeline
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate


def _make_catalog() -> SchemaCatalog:
    table = TableSchema(
        name="items",
        columns={
            "id": ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
            "name": ColumnInfo(name="name", data_type="TEXT"),
        },
    )
    return SchemaCatalog(schemas=["public"], tables={"items": table})


def test_missing_catalog_raises():
    pipeline = QueryPlanningPipeline(default_catalog=None)
    with pytest.raises(PipelineError):
        pipeline.train_semantic_phase(
            batches=[[TrainingInstance(question="q", gold_sql="SELECT 1;")]]
        )


def test_empty_batches_semantic_phase():
    catalog = _make_catalog()
    pipeline = QueryPlanningPipeline(default_catalog=catalog)
    cand = pipeline.train_semantic_phase(batches=[], auto_freeze=True)
    assert cand is not None
    assert cand.is_frozen
    assert pipeline.state == PipelineState.PHASE1_COMPLETED_FROZEN


def test_empty_batches_physical_phase():
    catalog = _make_catalog()
    pipeline = QueryPlanningPipeline(default_catalog=catalog)
    # Freeze semantic first
    p_sql = PromptCandidate(operational_directives="SQL rules", phase=OptimizationPhase.SEMANTIC)
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)

    cand = pipeline.train_physical_phase(batches=[], auto_freeze=True)
    assert cand is not None
    assert cand.is_frozen
    assert pipeline.state == PipelineState.READY_FOR_INFERENCE


def test_infer_when_executor_fails():
    catalog = _make_catalog()

    class FailingExecutor:
        def execute(self, sql, hint=None, baseline_profile=None):
            return QueryResult(error="Connection terminated unexpectedly")

    failing_exec = FailingExecutor()
    generator_backend = MockModelBackend(responses=["SELECT * FROM items;"])
    semantic_gen = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=failing_exec,
    )
    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        executor=failing_exec,
        default_catalog=catalog,
    )

    p_sql = PromptCandidate(operational_directives="SQL rules", phase=OptimizationPhase.SEMANTIC)
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)
    pipeline.state_machine.transition_to(PipelineState.READY_FOR_INFERENCE)

    res = pipeline.infer(question="All items", use_hints=False)
    assert not res.is_executable
    assert res.execution_error == "Connection terminated unexpectedly"


def test_infer_with_invalid_hint_pre_execution_rejection():
    catalog = _make_catalog()

    class DummyExecutor:
        def profile_baseline(self, sql):
            return BaselineProfile(
                sql=sql,
                execution_time_ms=50.0,
                planning_time_ms=1.0,
                telemetry=ExecutionTelemetry(actual_total_time_ms=50.0),
            )

        def execute(self, sql, hint=None, baseline_profile=None):
            # If hint is provided, it shouldn't execute with invalid hint
            return QueryResult(
                columns=["id"],
                rows=[(1,)],
                telemetry=ExecutionTelemetry(actual_total_time_ms=50.0),
            )

    dummy_exec = DummyExecutor()
    generator_backend = MockModelBackend(responses=["SELECT * FROM items;"])
    semantic_gen = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=dummy_exec,
    )
    # Model generates invalid hint referencing non-existent table and index
    phys_backend = MockGemmaModelBackend(
        responses=["/*+ IndexScan(nonexistent_table fake_idx) */"]
    )
    physical_opt = PhysicalPlanOptimizer(
        model_backend=phys_backend,
        executor=dummy_exec,
    )

    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        physical_optimizer=physical_opt,
        executor=dummy_exec,
        default_catalog=catalog,
    )

    p_sql = PromptCandidate(operational_directives="SQL rules", phase=OptimizationPhase.SEMANTIC)
    p_qo = PromptCandidate(operational_directives="Hints", phase=OptimizationPhase.PHYSICAL)
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)
    pipeline.state_machine.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)
    pipeline.state_machine.freeze_physical_prompt(p_qo)
    pipeline.state_machine.transition_to(PipelineState.READY_FOR_INFERENCE)

    res = pipeline.infer(question="All items")
    # Pre-execution validator rejected the hint!
    assert not res.is_valid_hint
    assert not res.is_verified
    assert res.is_executable
