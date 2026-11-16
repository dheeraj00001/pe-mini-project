import pytest
from pathlib import Path

from sql_query_planning.catalog.models import (
    ColumnInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.generator.semantic_generator import (
    MockModelBackend,
    SemanticSQLGenerator,
)
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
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
        name="employees",
        columns={
            "id": ColumnInfo(name="id", data_type="INTEGER", is_primary_key=True),
            "name": ColumnInfo(name="name", data_type="TEXT"),
            "salary": ColumnInfo(name="salary", data_type="INTEGER"),
        },
    )
    return SchemaCatalog(
        schemas=["public"],
        tables={"employees": table},
    )


class MockDatabaseExecutor:
    """Mock database executor returning predictable query results."""

    def __init__(self):
        self.executed_queries: list[str] = []

    def execute(self, sql: str, hint=None, baseline_profile=None):
        self.executed_queries.append(sql)
        # If query has 'SELECT 1;' or matching gold
        if "WHERE salary > 50000" in sql:
            return QueryResult(
                columns=["id", "name"],
                rows=[(1, "Alice"), (2, "Bob")],
                execution_time_ms=10.0,
            )
        elif "SELECT * FROM employees" in sql:
            return QueryResult(
                columns=["id", "name"],
                rows=[(1, "Alice"), (2, "Bob"), (3, "Charlie")],
                execution_time_ms=12.0,
            )
        return QueryResult(
            columns=["count"],
            rows=[(1,)],
            execution_time_ms=5.0,
        )


def test_train_semantic_phase_orchestration(tmp_path: Path):
    catalog = _make_dummy_catalog()
    mock_executor = MockDatabaseExecutor()

    # Generator backend returns valid SQL matching gold
    generator_backend = MockModelBackend(
        responses=[
            "SELECT id, name FROM employees WHERE salary > 50000;",
            "SELECT * FROM employees;",
        ]
    )
    semantic_generator = SemanticSQLGenerator(
        model_backend=generator_backend,
        executor=mock_executor,
    )

    # Critic backend
    critic_backend = MockGemmaModelBackend(
        responses=[
            '{"failure_symptom": "Mismatch", "root_cause": "Wrong filter", "prompt_deficiency": "Missing filter rule", "directional_mutation": "Add filter rules"}'
        ]
    )
    critic_llm = CriticLLM(model_backend=critic_backend)

    # Mutation backend
    mutation_backend = MockGemmaModelBackend(
        responses=[
            '{"operational_directives": "Updated directives with filter precision", "exemplar_bank": []}',
            '{"operational_directives": "Second mutation directives", "exemplar_bank": []}',
            '{"operational_directives": "Third mutation directives", "exemplar_bank": []}',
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
        semantic_generator=semantic_generator,
        critic_llm=critic_llm,
        protegi_optimizer=protegi_opt,
        executor=mock_executor,
        default_catalog=catalog,
        trace_file=trace_file,
        checkpoint_dir=checkpoint_dir,
    )

    assert pipeline.state == PipelineState.UNINITIALIZED

    seed_prompt = PromptCandidate(
        id="seed-sql-01",
        operational_directives="Base SQL directives.",
        exemplar_bank=[PromptExemplar(question="Q1", sql="SELECT 1;")],
        phase=OptimizationPhase.SEMANTIC,
    )

    batches = [
        [
            TrainingInstance(
                question="Find employees with high salary",
                gold_sql="SELECT id, name FROM employees WHERE salary > 50000;",
            ),
        ],
        [
            TrainingInstance(
                question="List all employees",
                gold_sql="SELECT * FROM employees;",
            ),
        ],
    ]

    frozen_p_sql = pipeline.train_semantic_phase(
        batches=batches,
        initial_prompt=seed_prompt,
        max_steps=2,
        convergence_threshold=1.0,
        auto_freeze=True,
    )

    # Assertions
    assert frozen_p_sql is not None
    assert frozen_p_sql.is_frozen
    assert pipeline.state == PipelineState.PHASE1_COMPLETED_FROZEN
    assert pipeline.frozen_semantic_prompt is not None
    assert pipeline.frozen_semantic_prompt.is_frozen
    assert pipeline.frozen_semantic_prompt.id == frozen_p_sql.id

    # Checkpoint and trace files should exist
    assert trace_file.exists()
    checkpoint_files = list(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) >= 1

    # Invariant: Cannot freeze another semantic prompt or run phase 1 again without resetting
    with pytest.raises(InvalidStateTransitionError):
        pipeline.train_semantic_phase(batches=batches)
