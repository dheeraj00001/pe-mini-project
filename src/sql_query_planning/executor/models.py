from typing import Any, Optional
from pydantic import BaseModel, Field

class ExecutionTelemetry(BaseModel):
    actual_total_time_ms: float = Field(default=0.0, description="Actual execution runtime in milliseconds")
    planning_time_ms: float = Field(default=0.0, description="Planning time in milliseconds")
    shared_hit_blocks: int = Field(default=0, description="Buffer shared hit blocks")
    shared_read_blocks: int = Field(default=0, description="Buffer shared read blocks")
    peak_memory_bytes: Optional[int] = Field(default=None, description="Peak memory/workmem usage across nodes in bytes")
    fallback_triggered: bool = Field(default=False, description="Whether execution fell back to baseline unhinted plan")
    timeout_ms: Optional[float] = Field(default=None, description="Adaptive timeout limit applied in milliseconds")
    plan_json: Optional[dict[str, Any]] = Field(default=None, description="Full EXPLAIN JSON tree payload")

class QueryResult(BaseModel):
    columns: list[str] = Field(default_factory=list)
    rows: list[tuple[Any, ...]] = Field(default_factory=list)
    telemetry: Optional[ExecutionTelemetry] = None
    error: Optional[str] = None

class BaselineProfile(BaseModel):
    sql: str
    execution_time_ms: float
    planning_time_ms: float
    telemetry: ExecutionTelemetry
