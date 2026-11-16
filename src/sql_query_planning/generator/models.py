from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, Field
from sql_query_planning.executor.models import QueryResult


class PromptExemplar(BaseModel):
    """Few-shot demonstration pair illustrating question-to-SQL translation."""

    question: str
    sql: str
    explanation: Optional[str] = None


class SemanticPrompt(BaseModel):
    """Target Prompt candidate for Semantic SQL Generation."""

    operational_directives: str
    exemplars: list[PromptExemplar] = Field(default_factory=list)

    def format_prompt(self, question: str, schema_context: str) -> str:
        """Renders the operational directives, exemplars, schema context, and user question."""
        sections: list[str] = [
            "### Operational Directives",
            self.operational_directives.strip(),
        ]

        if self.exemplars:
            sections.append("### Demonstrations")
            for idx, ex in enumerate(self.exemplars, start=1):
                demo_lines = [
                    f"Example {idx}:",
                    f"Question: {ex.question.strip()}",
                    f"SQL: {ex.sql.strip()}",
                ]
                if ex.explanation:
                    demo_lines.append(f"Explanation: {ex.explanation.strip()}")
                sections.append("\n".join(demo_lines))

        sections.append("### Database Schema")
        sections.append(schema_context.strip())

        sections.append("### Question")
        sections.append(question.strip())

        sections.append("### SQL")
        return "\n\n".join(sections).strip()


class TokenConstraintCheckResult(BaseModel):
    """Result of an incremental PICARD constraint check on a token or prefix."""

    is_valid: bool
    reason: Optional[str] = None
    clause_context: Optional[str] = None
    matched_identifier: Optional[str] = None


class ExecutionAccuracyResult(BaseModel):
    """Evaluation result comparing candidate query execution output with gold query output."""

    is_match: bool
    candidate_row_count: int = 0
    gold_row_count: int = 0
    reason: Optional[str] = None
    multiset_differences: Optional[dict[str, Any]] = None


class SemanticGenerationResult(BaseModel):
    """Complete structured output from SemanticSQLGenerator."""

    generated_sql: str
    raw_output: Optional[str] = None
    is_valid_syntax: bool = True
    is_valid_schema: bool = True
    is_executable: bool = False
    execution_result: Optional[QueryResult] = None
    execution_error: Optional[str] = None
    gold_result: Optional[QueryResult] = None
    execution_accuracy: Optional[float] = None
    accuracy_details: Optional[ExecutionAccuracyResult] = None
    masked_tokens_count: int = 0
    generation_tokens_count: int = 0
