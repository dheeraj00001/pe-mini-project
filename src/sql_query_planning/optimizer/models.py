from __future__ import annotations
from typing import Any, Optional, Union
from pydantic import BaseModel, Field
from sql_query_planning.catalog.models import GroundingContext
from sql_query_planning.executor.models import BaselineProfile, QueryResult


class PhysicalPromptExemplar(BaseModel):
    """Few-shot demonstration pair illustrating physical plan optimization reasoning and hints."""

    sql: str
    baseline_plan_summary: Optional[str] = None
    hints: str
    explanation: Optional[str] = None


class PhysicalPrompt(BaseModel):
    """Target Prompt candidate for Physical Plan Optimization."""

    operational_directives: str
    exemplars: list[PhysicalPromptExemplar] = Field(default_factory=list)

    def format_prompt(
        self,
        sql: str,
        grounding_context: Union[str, GroundingContext],
    ) -> str:
        """Renders the operational directives, exemplars, SQL query, and relational grounding context."""
        sections: list[str] = [
            "### Operational Directives",
            self.operational_directives.strip(),
        ]

        if self.exemplars:
            sections.append("### Demonstrations")
            for idx, ex in enumerate(self.exemplars, start=1):
                demo_lines = [
                    f"Example {idx}:",
                    f"Target Query: {ex.sql.strip()}",
                ]
                if ex.baseline_plan_summary:
                    demo_lines.append(f"Baseline Plan Summary: {ex.baseline_plan_summary.strip()}")
                demo_lines.append(f"Hints: {ex.hints.strip()}")
                if ex.explanation:
                    demo_lines.append(f"Explanation: {ex.explanation.strip()}")
                sections.append("\n".join(demo_lines))

        sections.append("### Target SQL Query")
        sections.append(sql.strip())

        sections.append("### Relational Grounding Context")
        if isinstance(grounding_context, GroundingContext):
            sections.append(grounding_context.full_prompt_context.strip())
        else:
            sections.append(str(grounding_context).strip())

        sections.append("### Optimizer Hints")
        return "\n\n".join(sections).strip()


class ParsedHint(BaseModel):
    """Structured representation of an individual pg_hint_plan directive."""

    hint_type: str
    raw_text: str
    is_negative: bool = False
    tables: list[str] = Field(default_factory=list)
    indexes: list[str] = Field(default_factory=list)
    join_order: Optional[Any] = None


class HintValidationResult(BaseModel):
    """Pre-execution validation result for a pg_hint_plan candidate string."""

    is_valid: bool = True
    parsed_hints: list[ParsedHint] = Field(default_factory=list)
    diagnostic_errors: list[str] = Field(default_factory=list)
    invalid_aliases: list[str] = Field(default_factory=list)
    invalid_indexes: list[str] = Field(default_factory=list)
    syntax_errors: list[str] = Field(default_factory=list)


class HintVerificationStatus(BaseModel):
    """Post-execution verification certifying whether requested hints were applied by DBMS planner."""

    is_verified: bool = False
    hint_ignored: bool = False
    applied_hints: list[ParsedHint] = Field(default_factory=list)
    ignored_hints: list[ParsedHint] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class DifferentialTelemetry(BaseModel):
    """Differential runtime, buffer page, and join tree telemetry comparing baseline vs hinted execution."""

    baseline_time_ms: float = 0.0
    hinted_time_ms: float = 0.0
    speedup_ratio: Optional[float] = None
    runtime_delta_ms: float = 0.0
    baseline_shared_hit_blocks: int = 0
    hinted_shared_hit_blocks: int = 0
    shared_hit_reduction: int = 0
    baseline_shared_read_blocks: int = 0
    hinted_shared_read_blocks: int = 0
    shared_read_reduction: int = 0
    baseline_join_tree: Optional[str] = None
    hinted_join_tree: Optional[str] = None
    join_tree_changed: bool = False
    operator_diffs: list[str] = Field(default_factory=list)
    scan_diffs: list[str] = Field(default_factory=list)


class PhysicalOptimizationResult(BaseModel):
    """Complete output produced by PhysicalPlanOptimizer."""

    sql: str
    raw_hint_output: Optional[str] = None
    clean_hint: Optional[str] = None
    validation_result: Optional[HintValidationResult] = None
    is_valid: bool = True
    execution_result: Optional[QueryResult] = None
    verification_status: Optional[HintVerificationStatus] = None
    is_verified: bool = False
    differential_telemetry: Optional[DifferentialTelemetry] = None
    speedup_ratio: Optional[float] = None
    diagnostic_error: Optional[str] = None
    baseline_profile: Optional[BaselineProfile] = None
