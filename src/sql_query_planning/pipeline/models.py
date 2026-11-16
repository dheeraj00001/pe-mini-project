from __future__ import annotations
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field

from sql_query_planning.executor.models import QueryResult
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    HintValidationResult,
    HintVerificationStatus,
)
from sql_query_planning.protegi.models import PromptCandidate


class PipelineState(str, Enum):
    """Execution state machine states for the Two-Phase Query Planning Pipeline."""

    UNINITIALIZED = "uninitialized"
    PHASE1_SEMANTIC_TRAINING = "phase1_semantic_training"
    PHASE1_COMPLETED_FROZEN = "phase1_completed_frozen"
    PHASE2_PHYSICAL_TRAINING = "phase2_physical_training"
    PHASE2_COMPLETED_FROZEN = "phase2_completed_frozen"
    READY_FOR_INFERENCE = "ready_for_inference"
    ERROR = "error"


class TrainingInstance(BaseModel):
    """A benchmark training instance (e.g., from Spider or BIRD)."""

    question: str
    db_id: Optional[str] = None
    gold_sql: Optional[str] = None
    schema_context: Optional[str] = None
    difficulty: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineInferenceResult(BaseModel):
    """Complete execution telemetry and result returned by the unified inference interface."""

    question: str
    generated_sql: str
    clean_hint: Optional[str] = None
    is_valid_syntax: bool = True
    is_valid_hint: bool = True
    is_verified: bool = False
    is_executable: bool = True
    fallback_triggered: bool = False
    columns: list[str] = Field(default_factory=list)
    rows: list[tuple[Any, ...]] = Field(default_factory=list)
    row_count: int = 0
    execution_time_ms: float = 0.0
    baseline_time_ms: Optional[float] = None
    speedup_ratio: Optional[float] = None
    execution_error: Optional[str] = None
    verification_status: Optional[HintVerificationStatus] = None
    validation_result: Optional[HintValidationResult] = None
    differential_telemetry: Optional[DifferentialTelemetry] = None
    query_result: Optional[QueryResult] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineCheckpoint(BaseModel):
    """Serializable optimization state snapshot."""

    state: PipelineState
    step: int = 0
    frozen_semantic_prompt: Optional[PromptCandidate] = None
    frozen_physical_prompt: Optional[PromptCandidate] = None
    active_semantic_beam: list[PromptCandidate] = Field(default_factory=list)
    active_physical_beam: list[PromptCandidate] = Field(default_factory=list)
    metrics_history: dict[str, list[float]] = Field(default_factory=dict)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineTraceEvent(BaseModel):
    """Structured event entry recorded during pipeline execution and training."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    step: int = 0
    phase: Optional[str] = None
    event_type: str
    details: dict[str, Any] = Field(default_factory=dict)
