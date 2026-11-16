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
    PhysicalPrompt,
    PhysicalPromptExemplar,
)
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer
from sql_query_planning.pipeline.checkpoint import PipelineCheckpointManager
from sql_query_planning.pipeline.exceptions import (
    InvalidStateTransitionError,
    PromptFreezingError,
)
from sql_query_planning.pipeline.models import (
    PipelineInferenceResult,
    PipelineState,
    TrainingInstance,
)
from sql_query_planning.pipeline.pipeline import QueryPlanningPipeline
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import PromptMutationEngine
from sql_query_planning.protegi.optimizer import ProTeGiOptimizer


def _make_e2e_catalog() -> SchemaCatalog:
    department_table = TableSchema(
        name="department",
        columns={
            "dept_id": ColumnInfo(name="dept_id", data_type="INTEGER", is_primary_key=True),
            "dept_name": ColumnInfo(name="dept_name", data_type="TEXT"),
        },
        indexes=[
            IndexInfo(name="dept_pkey", table_name="department", columns=["dept_id"], is_primary=True),
        ],
    )
    student_table = TableSchema(
        name="student",
        columns={
            "student_id": ColumnInfo(name="student_id", data_type="INTEGER", is_primary_key=True),
            "student_name": ColumnInfo(name="student_name", data_type="TEXT"),
            "dept_id": ColumnInfo(name="dept_id", data_type="INTEGER"),
            "gpa": ColumnInfo(name="gpa", data_type="FLOAT"),
        },
        indexes=[
            IndexInfo(name="student_pkey", table_name="student", columns=["student_id"], is_primary=True),
            IndexInfo(name="idx_student_dept", table_name="student", columns=["dept_id"]),
        ],
    )
    return SchemaCatalog(
        schemas=["public"],
        tables={
            "department": department_table,
            "student": student_table,
        },
    )


class E2EMockDatabaseExecutor:
    """Predictable executor supporting baseline profiling and hinted queries."""

    def __init__(self):
        self.call_history: list[str] = []

    def profile_baseline(self, sql: str) -> BaselineProfile:
        return BaselineProfile(
            sql=sql,
            execution_time_ms=80.0,
            planning_time_ms=2.0,
            telemetry=ExecutionTelemetry(
                actual_total_time_ms=80.0,
                planning_time_ms=2.0,
                plan_json={
                    "Node Type": "Hash Join",
                    "Plans": [
                        {"Node Type": "Seq Scan", "Relation Name": "department"},
                        {"Node Type": "Seq Scan", "Relation Name": "student"},
                    ],
                },
            ),
        )

    def execute(self, sql: str, hint=None, baseline_profile=None) -> QueryResult:
        full_sql = f"{hint} {sql}" if hint else sql
        self.call_history.append(full_sql)

        if "SELECT student_name" in sql:
            return QueryResult(
                columns=["student_name"],
                rows=[("Alice",), ("Bob",)],
                telemetry=ExecutionTelemetry(
                    actual_total_time_ms=20.0,
                    planning_time_ms=1.0,
                    plan_json={
                        "Node Type": "Hash Join",
                        "Plans": [
                            {"Node Type": "Index Scan", "Relation Name": "department", "Index Name": "dept_pkey"},
                            {"Node Type": "Index Scan", "Relation Name": "student", "Index Name": "idx_student_dept"},
                        ],
                    },
                ),
            )
        return QueryResult(
            columns=["count"],
            rows=[(10,)],
            telemetry=ExecutionTelemetry(
                actual_total_time_ms=15.0,
                planning_time_ms=0.5,
                plan_json={"Node Type": "Seq Scan", "Relation Name": "department"},
            ),
        )


def test_full_pipeline_lifecycle_e2e(tmp_path: Path):
    catalog = _make_e2e_catalog()
    executor = E2EMockDatabaseExecutor()

    # Generator backend
    gen_backend = MockModelBackend(
        responses=[
            "SELECT student_name FROM student JOIN department ON student.dept_id = department.dept_id WHERE dept_name = 'CS';",
        ]
    )
    semantic_gen = SemanticSQLGenerator(
        model_backend=gen_backend,
        executor=executor,
    )

    # Physical plan optimizer backend
    phys_backend = MockGemmaModelBackend(
        responses=[
            "/*+ HashJoin(student department) IndexScan(student idx_student_dept) */"
        ]
    )
    physical_opt = PhysicalPlanOptimizer(
        model_backend=phys_backend,
        executor=executor,
    )

    # Critic backend
    critic_backend = MockGemmaModelBackend(
        responses=[
            '{"failure_symptom": "Slow join", "root_cause": "SeqScan", "prompt_deficiency": "Missing IndexScan rule", "directional_mutation": "Use IndexScan"}'
        ]
    )
    critic_llm = CriticLLM(model_backend=critic_backend)

    # Mutation backend
    mutation_backend = MockGemmaModelBackend(
        responses=[
            '{"operational_directives": "Optimized directive variant 1.", "exemplar_bank": []}',
            '{"operational_directives": "Optimized directive variant 2.", "exemplar_bank": []}',
        ]
    )
    mutation_engine = PromptMutationEngine(model_backend=mutation_backend)

    protegi_opt = ProTeGiOptimizer(
        critic_llm=critic_llm,
        mutation_engine=mutation_engine,
        beam_width=2,
        expansion_factor=2,
    )

    trace_file = tmp_path / "traces" / "e2e_trace.jsonl"
    checkpoint_dir = tmp_path / "checkpoints"

    pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        physical_optimizer=physical_opt,
        critic_llm=critic_llm,
        protegi_optimizer=protegi_opt,
        executor=executor,
        default_catalog=catalog,
        trace_file=trace_file,
        checkpoint_dir=checkpoint_dir,
    )

    # --- Phase 1: Semantic Optimization ---
    assert pipeline.state == PipelineState.UNINITIALIZED
    phase1_batches = [
        [
            TrainingInstance(
                question="List students in CS department",
                gold_sql="SELECT student_name FROM student JOIN department ON student.dept_id = department.dept_id WHERE dept_name = 'CS';",
            )
        ]
    ]

    frozen_p_sql = pipeline.train_semantic_phase(
        batches=phase1_batches,
        max_steps=1,
        auto_freeze=True,
    )

    assert pipeline.state == PipelineState.PHASE1_COMPLETED_FROZEN
    assert frozen_p_sql.is_frozen
    assert pipeline.frozen_semantic_prompt is not None
    assert pipeline.frozen_semantic_prompt.is_frozen

    # Invariant: Attempting to mutate frozen P_SQL* raises error
    with pytest.raises(PromptFreezingError):
        pipeline.frozen_semantic_prompt.record_reward(1.0)

    # --- Phase 2: Physical Optimization ---
    phase2_batches = [
        [
            TrainingInstance(
                question="List students in CS department",
                gold_sql="SELECT student_name FROM student JOIN department ON student.dept_id = department.dept_id WHERE dept_name = 'CS';",
            )
        ]
    ]

    frozen_p_qo = pipeline.train_physical_phase(
        batches=phase2_batches,
        max_steps=1,
        auto_freeze=True,
    )

    assert pipeline.state == PipelineState.READY_FOR_INFERENCE
    assert frozen_p_qo.is_frozen
    assert pipeline.frozen_physical_prompt is not None
    assert pipeline.frozen_physical_prompt.is_frozen
    assert pipeline.is_ready_for_inference()

    # Invariant: Attempting to mutate frozen P_QO* raises error
    with pytest.raises(PromptFreezingError):
        pipeline.frozen_physical_prompt.record_reward(2.0)

    # --- Inference ---
    inference_result = pipeline.infer(question="List students in CS department")
    assert isinstance(inference_result, PipelineInferenceResult)
    assert inference_result.is_executable
    assert inference_result.clean_hint == "/*+ HashJoin(student department) IndexScan(student idx_student_dept) */"
    assert inference_result.columns == ["student_name"]
    assert len(inference_result.rows) == 2
    assert inference_result.execution_time_ms == 20.0
    assert inference_result.speedup_ratio is not None
    assert inference_result.speedup_ratio == 4.0  # 80.0 / 20.0

    # --- Checkpoint Persistence & Reloading ---
    saved_checkpoint_path = pipeline.save_checkpoint(checkpoint_dir / "final_model.json")
    assert saved_checkpoint_path.exists()

    # Create new fresh uninitialized pipeline and restore from checkpoint
    restored_pipeline = QueryPlanningPipeline(
        semantic_generator=semantic_gen,
        physical_optimizer=physical_opt,
        executor=executor,
        default_catalog=catalog,
    )
    assert restored_pipeline.state == PipelineState.UNINITIALIZED
    assert not restored_pipeline.is_ready_for_inference()

    restored_pipeline.load_checkpoint(saved_checkpoint_path)
    assert restored_pipeline.state == PipelineState.READY_FOR_INFERENCE
    assert restored_pipeline.is_ready_for_inference()
    assert restored_pipeline.frozen_semantic_prompt is not None
    assert restored_pipeline.frozen_semantic_prompt.id == frozen_p_sql.id
    assert restored_pipeline.frozen_physical_prompt is not None
    assert restored_pipeline.frozen_physical_prompt.id == frozen_p_qo.id

    # Restored pipeline can run inference immediately
    restored_res = restored_pipeline.infer(question="List students in CS department")
    assert restored_res.is_executable
    assert len(restored_res.rows) == 2

    # --- Trace Event Sequence Audit ---
    trace_mgr = PipelineCheckpointManager()
    events = trace_mgr.read_trace_events(trace_file)
    event_types = [e.event_type for e in events]
    assert "PHASE1_INITIALIZED" in event_types
    assert "PROMPT_FROZEN" in event_types
    assert "PHASE2_INITIALIZED" in event_types
    assert "INFERENCE_EXECUTED" in event_types
