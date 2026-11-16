import pytest
from sql_query_planning.generator.prompt import (
    DEFAULT_EXEMPLAR_BANK,
    POSTGRES_OPERATIONAL_DIRECTIVES,
    create_default_semantic_prompt,
)


def test_default_prompt_directives_contain_dialect_guards():
    directives = POSTGRES_OPERATIONAL_DIRECTIVES
    # Check PostgreSQL ANSI dialect directives
    assert "PostgreSQL" in directives
    assert "COALESCE" in directives
    assert "strftime" in directives  # specifically instructed to avoid SQLite strftime
    assert "EXTRACT" in directives or "DATE_TRUNC" in directives
    assert "::" in directives or "CAST" in directives
    assert "backtick" in directives.lower() or "`" in directives


def test_default_prompt_has_exemplars():
    prompt = create_default_semantic_prompt()
    assert len(prompt.exemplars) >= 2
    # Check that exemplars use PostgreSQL syntax
    for ex in prompt.exemplars:
        assert ";" in ex.sql
        assert "`" not in ex.sql  # No backticks
        assert "strftime" not in ex.sql.lower()


def test_prompt_formatting_with_schema_and_question():
    prompt = create_default_semantic_prompt()
    rendered = prompt.format_prompt(
        question="Which students scored above 90 in Math?",
        schema_context="Table: students\nColumns:\n  - student_id: integer\n  - score: integer",
    )
    assert "### Operational Directives" in rendered
    assert "### Demonstrations" in rendered
    assert "### Database Schema" in rendered
    assert "Table: students" in rendered
    assert "Which students scored above 90 in Math?" in rendered
    assert rendered.endswith("### SQL")
