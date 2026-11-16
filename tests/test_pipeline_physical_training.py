import pytest
from pathlib import Path

from sql_query_planning.catalog.models import (
    ColumnInfo,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.critic.critic import CriticLLM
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
    HintValidationResult,
    HintVerificationStatus,
    ParsedHint,
    PhysicalOptimizationResult,
    PhysicalPrompt,
    PhysicalPromptExemplar,
)
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer
from sql_query_planning.pipeline.exceptions import (
    InvalidStateTransitionError,
    PromptFreezingError,
)
from sql_query_planning.pipeline.models import (
    PipelineState,
    TrainingInstance,
)
from sql_query_planning.pipeline.pipeline import QueryPlanningPipeline
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import PromptMutationEngine
from sql_query_planning.protegi.optimizer import ProTeGiOptimizer


def _make_dummy_catalog() -> SchemaCatalog:
    table = TableSchema(
        name="orders",
        columns={
            "id": ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
            "customer_id": ColumnInfo(name="customer_id", data_type="INTEGER"),
            "amount": ColumnInfo(name="amount", data_type="FLOAT"),
        },
        indexes=[
            IndexInfo(name="orders_pkey", table_name="orders", columns=["id"], is_primary=True),
        ],
    )
    return SchemaCatalog(
        schemas=["public"],
        tables={"orders": table},
    )


class MockPhysicalDatabaseExecutor:
    """Mock database executor returning predictable baseline profiles and hinted query results."""

    def __init__(self):
        self.executed_queries: list[str] = []

    def profile_baseline(self, sql: str) -> BaselineProfile:
        return BaselineProfile(
            sql=sql,
            execution_time_ms=100.0,
            planning_time_ms=2.0,
            telemetry=ExecutionTelemetry(
                actual_total_time_ms=100.0,
                planning_time_ms=2.0,
                plan_json={"Node Type": "Seq Scan", "Relation Name": "orders"},
            ),
        )

    def execute(self, sql: str, hint=None, baseline_profile=None) -> QueryResult:
        self.executed_queries.append(f"{hint} {sql}" if hint else sql)
        # If hint includes HashJoin or IndexScan, fast execution
        exec_time = 25.0 if hint and "IndexScan" in hint else 80.0
        return QueryResult(
            columns=["id", "amount"],
            rows=[(1, 99.9)],
            execution_time_ms=exec_time,
            telemetry=ExecutionTelemetry(
                actual_total_time_ms=exec_time,
                planning_time_ms=1.0,
                plan_json={"Node Type": "Index Scan", "Relation Name": "orders", "Index Name": "orders_pkey"},
            ),
        )


def test_train_physical_phase_prerequisite_enforced():
    catalog = _make_dummy_catalog()
    pipeline = QueryPlanningPipeline(default_catalog=catalog)

    batches = [[TrainingInstance(question="Total amount", gold_sql="SELECT * FROM orders;")]]

    # Cannot train physical phase before semantic phase is completed/frozen
    with pytest.raises((InvalidStateTransitionError, PromptFreezingError)):
        pipeline.train_physical_phase(batches=batches)


def test_train_physical_phase_orchestration(tmp_path: Path):
    catalog = _make_dummy_catalog()
    mock_executor = MockPhysicalDatabaseExecutor()

    # Generator backend
    generator_backend = MockModelBackend(
        responses=["SELECT id, amount FROM orders WHERE amount > 50.0;"]
    )
    semantic_gen = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=mock_executor,
    )

    # Physical optimizer backend returns valid hint
    phys_backend = MockGemmaModelBackend(
        responses=["/*+ IndexScan(orders) */"]
    )
    physical_opt = PhysicalPlanOptimizer(
        model_backend=phys_backend,
        executor=mock_executor,
    )

    # Critic backend
    critic_backend = MockGemmaModelBackend(
        responses=[
            '{"failure_symptom": "Latency slowdown", "root_cause": "SeqScan on large table", "prompt_deficiency": "Missing IndexScan rule", "directional_mutation": "Favor IndexScan for selective filters"}'
        ]
    )
    critic_llm = CriticLLM(model_backend=critic_backend)

    # Mutation backend
    mutation_backend = MockGemmaModelBackend(
        responses=[
            '{"operational_directives": "Favor IndexScan for selective filters.", "exemplar_bank": []}',
            '{"operational_directives": "Second physical mutation directives.", "exemplar_bank": []}',
        ]
    )
    mutation_engine = PromptMutationEngine(model_backend=mutation_backend)

    protegi_opt = ProTeGiOptimizer(
        critic_llm=critic_llm,
        mutation_engine=mutation_engine,
        beam_width=2,
        expansion_factor=2,
    )

    trace_file = tmp_path / "traces" / "pipeline_trace.jsonl"
    checkpoint_dir = tmp_path / "checkpoints"

    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        physical_optimizer=physical_opt,
        critic_llm=critic_llm,
        protegi_optimizer=protegi_opt,
        executor=mock_executor,
        default_catalog=catalog,
        trace_file=trace_file,
        checkpoint_dir=checkpoint_dir,
    )

    # Freeze semantic prompt first
    p_sql = PromptCandidate(
        id="psql-frozen-01",
        operational_directives="Frozen SQL rules.",
        phase=OptimizationPhase.SEMANTIC,
    )
    pipeline.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    pipeline.state_machine.freeze_semantic_prompt(p_sql)
    assert pipeline.state == PipelineState.PHASE1_COMPLETED_FROZEN

    seed_phys_prompt = PromptCandidate(
        id="seed-qo-01",
        operational_directives="Base physical planning directives.",
        phase=OptimizationPhase.PHYSICAL,
    )

    batches = [
        [
            TrainingInstance(
                question="High orders",
                gold_sql="SELECT id, amount FROM orders WHERE amount > 50.0;",
            )
        ]
    ]

    frozen_p_qo = pipeline.train_physical_phase(
        batches=batches,
        initial_prompt=seed_phys_prompt,
        max_steps=1,
        auto_freeze=True,
    )

    assert frozen_p_qo is not None
    assert frozen_p_qo.is_frozen
    assert pipeline.state == PipelineState.READY_FOR_INFERENCE
    assert pipeline.frozen_physical_prompt is not None
    assert pipeline.frozen_physical_prompt.is_frozen
    assert pipeline.is_ready_for_inference()
