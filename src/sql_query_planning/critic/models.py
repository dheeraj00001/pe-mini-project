from __future__ import annotations
from typing import Any
from pydantic import BaseModel, Field, field_validator, model_validator


class SemanticDiagnosticGradient(BaseModel):
    """Structured four-field diagnostic textual gradient for Phase 1 semantic failures."""

    failure_symptom: str = Field(
        description="Empirical failure observed during semantic SQL compilation or execution against gold benchmark.",
    )
    root_cause_analysis: str = Field(
        description="Technical relational diagnosis explaining the syntactic or semantic flaw in the candidate query.",
    )
    prompt_deficiency: str = Field(
        description="Specific omission, ambiguity, or misleading pattern in the active Target Prompt (directives or exemplars).",
    )
    directional_mutation_directive: str = Field(
        description="Concrete, actionable instruction directing the Optimizer LLM on how to revise the target prompt.",
    )

    @field_validator(
        "failure_symptom",
        "root_cause_analysis",
        "prompt_deficiency",
        "directional_mutation_directive",
        mode="before",
    )
    @classmethod
    def validate_non_empty_str(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Diagnostic gradient fields must be strings.")
        v_stripped = v.strip()
        if not v_stripped:
            raise ValueError("Diagnostic gradient fields cannot be empty.")
        return v_stripped

    def to_dict(self) -> dict[str, str]:
        """Returns the four gradient fields as a plain dictionary."""
        return self.model_dump()

    def to_textual_gradient(self) -> str:
        """Formats the four gradient fields into a human-readable textual gradient block."""
        return (
            f"### Semantic Diagnostic Gradient\n"
            f"Failure Symptom: {self.failure_symptom}\n"
            f"Root Cause Analysis: {self.root_cause_analysis}\n"
            f"Prompt Deficiency: {self.prompt_deficiency}\n"
            f"Directional Mutation Directive: {self.directional_mutation_directive}"
        )


class PhysicalDiagnosticGradient(BaseModel):
    """Structured four-field diagnostic textual gradient for Phase 2 physical regressions."""

    performance_symptom: str = Field(
        description="Empirical performance regression observed during query execution (timeout, slowdown, buffer bloat, ignored hint).",
    )
    root_cause_analysis: str = Field(
        description="Technical relational diagnosis explaining the physical execution bottleneck or optimizer hint rejection.",
    )
    prompt_deficiency: str = Field(
        description="Specific omission, ambiguity, or misleading pattern in the active Physical Target Prompt (directives or exemplars).",
    )
    directional_mutation_directive: str = Field(
        description="Concrete, actionable instruction directing the Optimizer LLM on how to revise physical planning directives or exemplars.",
    )

    @model_validator(mode="before")
    @classmethod
    def map_failure_symptom_alias(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # Support ADR-0009 uniform field name 'failure_symptom' as alias for 'performance_symptom'
            if "failure_symptom" in data and "performance_symptom" not in data:
                data["performance_symptom"] = data["failure_symptom"]
        return data

    @property
    def failure_symptom(self) -> str:
        """Uniform ADR-0009 field alias for performance_symptom."""
        return self.performance_symptom

    @field_validator(
        "performance_symptom",
        "root_cause_analysis",
        "prompt_deficiency",
        "directional_mutation_directive",
        mode="before",
    )
    @classmethod
    def validate_non_empty_str(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Diagnostic gradient fields must be strings.")
        v_stripped = v.strip()
        if not v_stripped:
            raise ValueError("Diagnostic gradient fields cannot be empty.")
        return v_stripped

    def to_dict(self) -> dict[str, str]:
        """Returns the four gradient fields as a plain dictionary."""
        return self.model_dump()

    def to_textual_gradient(self) -> str:
        """Formats the four gradient fields into a human-readable textual gradient block."""
        return (
            f"### Physical Diagnostic Gradient\n"
            f"Performance Symptom: {self.performance_symptom}\n"
            f"Root Cause Analysis: {self.root_cause_analysis}\n"
            f"Prompt Deficiency: {self.prompt_deficiency}\n"
            f"Directional Mutation Directive: {self.directional_mutation_directive}"
        )
