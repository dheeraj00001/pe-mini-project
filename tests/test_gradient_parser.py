import pytest

from sql_query_planning.critic.exceptions import (
    GradientJSONDecodeError,
    GradientValidationError,
)
from sql_query_planning.critic.models import (
    SemanticDiagnosticGradient,
    PhysicalDiagnosticGradient,
)
from sql_query_planning.critic.parser import DiagnosticGradientParser


def test_parse_semantic_gradient_json_block():
    raw_response = """
Here is my analysis of the query execution failure:

```json
{
  "failure_symptom": "Candidate query returned 0 rows due to empty intersection; gold query returned 14 rows.",
  "root_cause_analysis": "Incorrect INNER JOIN on departments.dept_id = employees.id instead of employees.dept_id caused null join match.",
  "prompt_deficiency": "The exemplar bank demonstrates joining on matching primary key names rather than foreign key definitions.",
  "directional_mutation_directive": "Mutate exemplar 2 to illustrate resolving asymmetric foreign key column names using relational schema references."
}
```
Hope this helps!
"""
    parser = DiagnosticGradientParser()
    gradient = parser.parse_semantic(raw_response)
    assert isinstance(gradient, SemanticDiagnosticGradient)
    assert "Candidate query returned 0 rows" in gradient.failure_symptom
    assert "departments.dept_id = employees.id" in gradient.root_cause_analysis
    assert "exemplar bank" in gradient.prompt_deficiency
    assert "Mutate exemplar 2" in gradient.directional_mutation_directive


def test_parse_physical_gradient_raw_json():
    raw_response = """
{
  "performance_symptom": "Planner ignored IndexScan(t1 pk_idx) hint, resulting in 5.2x latency slowdown and 45000 shared read blocks.",
  "root_cause_analysis": "Target SQL used table alias 't' in SELECT while hint specified 't1', causing pg_hint_plan to silently discard the directive.",
  "prompt_deficiency": "Directives lack a rule mandating strict table alias correspondence between SQL AST and hint parameters.",
  "directional_mutation_directive": "Add explicit rule: 'Every table or alias referenced in an optimizer hint must match the EXACT query alias defined in the SQL FROM/JOIN clause.'"
}
"""
    parser = DiagnosticGradientParser()
    gradient = parser.parse_physical(raw_response)
    assert isinstance(gradient, PhysicalDiagnosticGradient)
    assert "Planner ignored IndexScan" in gradient.performance_symptom
    assert "table alias 't'" in gradient.root_cause_analysis
    assert "table alias correspondence" in gradient.prompt_deficiency
    assert "EXACT query alias" in gradient.directional_mutation_directive


def test_parse_gradient_invalid_json():
    raw_response = "I cannot determine why the query failed because no schema was provided."
    parser = DiagnosticGradientParser()
    with pytest.raises(GradientJSONDecodeError):
        parser.parse_semantic(raw_response)


def test_parse_gradient_missing_keys():
    raw_response = """
```json
{
  "failure_symptom": "Syntax error at or near 'GROUP'",
  "root_cause_analysis": "Misplaced HAVING clause before WHERE clause"
}
```
"""
    parser = DiagnosticGradientParser()
    with pytest.raises(GradientValidationError) as exc_info:
        parser.parse_semantic(raw_response)
    assert "Missing required field" in str(exc_info.value) or "validation" in str(exc_info.value).lower()


def test_parse_gradient_rejects_generic_insubstantial_reasoning():
    # Tests that generic placeholder feedback without substantive relational reasoning is rejected
    generic_responses = [
        # Placeholders
        {
            "failure_symptom": "N/A",
            "root_cause_analysis": "Error in query",
            "prompt_deficiency": "Bad prompt",
            "directional_mutation_directive": "Fix the prompt",
        },
        # Empty or too short
        {
            "failure_symptom": "Failed",
            "root_cause_analysis": "Bug",
            "prompt_deficiency": "None",
            "directional_mutation_directive": "Unknown",
        },
        # Lack of substantive diagnostic reasoning
        {
            "failure_symptom": "Query failed",
            "root_cause_analysis": "Something went wrong in execution",
            "prompt_deficiency": "Prompt is not good enough",
            "directional_mutation_directive": "Make prompt better",
        },
    ]

    parser = DiagnosticGradientParser(min_field_length=15)
    for sample in generic_responses:
        with pytest.raises(GradientValidationError):
            parser.validate_semantic_dict(sample)
