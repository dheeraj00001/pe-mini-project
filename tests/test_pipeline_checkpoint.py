import json
import pytest
from pathlib import Path

from sql_query_planning.generator.models import PromptExemplar
from sql_query_planning.optimizer.models import PhysicalPromptExemplar
from sql_query_planning.pipeline.checkpoint import PipelineCheckpointManager
from sql_query_planning.pipeline.exceptions import PipelineError
from sql_query_planning.pipeline.models import (
    PipelineCheckpoint,
    PipelineState,
    PipelineTraceEvent,
)
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate


def test_save_and_load_checkpoint_roundtrip(tmp_path: Path):
    checkpoint_file = tmp_path / "checkpoints" / "pipeline_step_5.json"

    p_sql = PromptCandidate(
        id="psql-001",
        operational_directives="Operational directives for SQL.",
        exemplar_bank=[PromptExemplar(question="What is total sales?", sql="SELECT sum(amount) FROM sales;")],
        phase=OptimizationPhase.SEMANTIC,
        is_frozen=True,
        mean_reward=0.85,
    )
    p_qo = PromptCandidate(
        id="pqo-001",
        operational_directives="Operational directives for pg_hint_plan.",
        exemplar_bank=[PhysicalPromptExemplar(sql="SELECT * FROM t;", hints="/*+ HashJoin(a b) */")],
        phase=OptimizationPhase.PHYSICAL,
        is_frozen=True,
        mean_reward=1.42,
    )

    checkpoint = PipelineCheckpoint(
        state=PipelineState.READY_FOR_INFERENCE,
        step=5,
        frozen_semantic_prompt=p_sql,
        frozen_physical_prompt=p_qo,
        active_semantic_beam=[p_sql],
        active_physical_beam=[p_qo],
        metrics_history={"semantic_ex": [0.6, 0.75, 0.85], "physical_reward": [1.0, 1.2, 1.42]},
        metadata={"spider_batch_size": 8},
    )

    manager = PipelineCheckpointManager()
    saved_path = manager.save_checkpoint(checkpoint, checkpoint_file)
    assert saved_path.exists()

    loaded = manager.load_checkpoint(checkpoint_file)
    assert loaded.state == PipelineState.READY_FOR_INFERENCE
    assert loaded.step == 5
    assert loaded.frozen_semantic_prompt is not None
    assert loaded.frozen_semantic_prompt.id == "psql-001"
    assert loaded.frozen_semantic_prompt.is_frozen
    assert loaded.frozen_physical_prompt is not None
    assert loaded.frozen_physical_prompt.id == "pqo-001"
    assert loaded.metrics_history["semantic_ex"] == [0.6, 0.75, 0.85]
    assert loaded.metadata["spider_batch_size"] == 8


def test_record_and_read_trace_events(tmp_path: Path):
    trace_file = tmp_path / "traces" / "pipeline_trace.jsonl"
    manager = PipelineCheckpointManager()

    event1 = PipelineTraceEvent(
        step=1,
        phase="semantic",
        event_type="BATCH_EVALUATION",
        details={"accuracy": 0.75, "batch_size": 4},
    )
    event2 = PipelineTraceEvent(
        step=2,
        phase="semantic",
        event_type="PROMPT_FROZEN",
        details={"candidate_id": "psql-001", "mean_reward": 0.9},
    )

    manager.record_event(trace_file, event1)
    manager.record_event(trace_file, event2)

    events = manager.read_trace_events(trace_file)
    assert len(events) == 2
    assert events[0].step == 1
    assert events[0].event_type == "BATCH_EVALUATION"
    assert events[0].details["accuracy"] == 0.75
    assert events[1].step == 2
    assert events[1].event_type == "PROMPT_FROZEN"


def test_load_nonexistent_or_corrupt_checkpoint_raises(tmp_path: Path):
    manager = PipelineCheckpointManager()

    with pytest.raises(PipelineError):
        manager.load_checkpoint(tmp_path / "nonexistent.json")

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("not json content", encoding="utf-8")
    with pytest.raises(PipelineError):
        manager.load_checkpoint(bad_file)
