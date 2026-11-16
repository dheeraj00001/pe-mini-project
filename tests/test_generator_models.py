from pydantic import ValidationError
import pytest
from sql_query_planning.generator.models import (
    ExecutionAccuracyResult,
    PromptExemplar,
    SemanticGenerationResult,
    SemanticPrompt,
    TokenConstraintCheckResult,
)


def test_prompt_exemplar_creation():
    ex = PromptExemplar(
        question="What are the names of all employees?",
        sql="SELECT name FROM employees;",
        explanation="Simple projection from employees table",
    )
    assert ex.question == "What are the names of all employees?"
    assert ex.sql == "SELECT name FROM employees;"
    assert ex.explanation == "Simple projection from employees table"


def test_semantic_prompt_formatting():
    prompt = SemanticPrompt(
        operational_directives="You must output valid PostgreSQL ANSI SQL.",
        exemplars=[
            PromptExemplar(
                question="Find active users",
                sql="SELECT id, name FROM users WHERE active = TRUE;",
            )
        ],
    )
    formatted = prompt.format_prompt(
        question="Find all departments",
        schema_context="Table: departments\nColumns: - id: integer\n - name: text",
    )
    assert "You must output valid PostgreSQL ANSI SQL." in formatted
    assert "Find active users" in formatted
    assert "Table: departments" in formatted
    assert "Find all departments" in formatted


def test_execution_accuracy_result():
    res = ExecutionAccuracyResult(
        is_match=True,
        candidate_row_count=5,
        gold_row_count=5,
        reason=None,
    )
    assert res.is_match is True
    assert res.candidate_row_count == 5


def test_semantic_generation_result():
    gen_res = SemanticGenerationResult(
        generated_sql="SELECT name FROM employees;",
        is_valid_syntax=True,
        is_valid_schema=True,
        is_executable=True,
        execution_accuracy=1.0,
        masked_tokens_count=3,
        generation_tokens_count=12,
    )
    assert gen_res.is_executable is True
    assert gen_res.execution_accuracy == 1.0
    assert gen_res.masked_tokens_count == 3


def test_token_constraint_check_result():
    chk = TokenConstraintCheckResult(
        is_valid=False,
        reason="Table 'ghost_table' does not exist in catalog",
        clause_context="FROM",
    )
    assert chk.is_valid is False
    assert "ghost_table" in chk.reason
