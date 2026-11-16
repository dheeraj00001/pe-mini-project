import json
import pytest

from sql_query_planning.catalog.models import (
    ColumnInfo,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.critic.exceptions import (
    GradientJSONDecodeError,
    GradientValidationError,
)
from sql_query_planning.critic.parser import DiagnosticGradientParser
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.optimizer.backend import MockGemmaModelBackend


def test_schema_catalog_and_table_schema_formatting():
    dept = TableSchema(
        name="departments",
        schema_name="public",
        columns={
            "dept_id": ColumnInfo(name="dept_id", data_type="integer", is_primary_key=True),
            "dept_name": ColumnInfo(name="dept_name", data_type="text"),
        },
        primary_keys=["dept_id"],
    )
    catalog = SchemaCatalog(schemas=["public"], tables={"departments": dept})

    recorded_prompts = []

    def mock_gen(prompt: str, temperature: float = 0.0) -> str:
        recorded_prompts.append(prompt)
        return json.dumps({
            "failure_symptom": "Syntax error encountered during compilation.",
            "root_cause_analysis": "Invalid table alias reference in project list.",
            "prompt_deficiency": "Directives lack schema alias grounding rules.",
            "directional_mutation_directive": "Add directive: 'Always reference valid schema table names and declared aliases.'",
        })

    backend = MockGemmaModelBackend(generator_fn=mock_gen)
    critic = CriticLLM(model_backend=backend)

    # Test TableSchema input
    critic.diagnose_semantic(
        question="Find department name",
        schema_context=dept,
        failed_sql="SELECT d.name FROM departments d;",
        target_prompt="Translate question to SQL.",
        execution_error="column d.name does not exist",
    )
    assert "departments" in recorded_prompts[0]
    assert "dept_id" in recorded_prompts[0]

    # Test SchemaCatalog input
    critic.diagnose_semantic(
        question="Find department name",
        schema_context=catalog,
        failed_sql="SELECT d.name FROM departments d;",
        target_prompt="Translate question to SQL.",
        execution_error="column d.name does not exist",
    )
    assert "departments" in recorded_prompts[1]
    assert "dept_id" in recorded_prompts[1]


def test_conversational_preamble_and_postamble():
    raw_response = """
Greetings! After inspecting the database telemetry and the plan tree, here is my diagnostic gradient:

```json
{
  "performance_symptom": "Query experienced a 4.2x slowdown compared to the baseline unhinted plan.",
  "root_cause_analysis": "The forced MergeJoin required an expensive in-memory sort on unindexed columns.",
  "prompt_deficiency": "The operational directives instruct the model to prefer MergeJoin without checking if columns are presorted.",
  "directional_mutation_directive": "Mutate directive: 'Only use MergeJoin if input relations have indexed ordering or small row counts.'"
}
```

Please apply this mutation in the next iteration.
"""
    parser = DiagnosticGradientParser()
    gradient = parser.parse_physical(raw_response)
    assert "4.2x slowdown" in gradient.performance_symptom
    assert "expensive in-memory sort" in gradient.root_cause_analysis
    assert "operational directives instruct" in gradient.prompt_deficiency
    assert "Only use MergeJoin if" in gradient.directional_mutation_directive


def test_reject_whitespace_only_gradient():
    parser = DiagnosticGradientParser()
    payload = {
        "failure_symptom": "   ",
        "root_cause_analysis": "Valid root cause analysis explanation here.",
        "prompt_deficiency": "Valid prompt deficiency explanation here.",
        "directional_mutation_directive": "Valid directional mutation directive here.",
    }
    with pytest.raises(GradientValidationError):
        parser.validate_semantic_dict(payload)


def test_reject_short_field_gradient():
    parser = DiagnosticGradientParser(min_field_length=20)
    payload = {
        "failure_symptom": "Too short",
        "root_cause_analysis": "Valid root cause analysis explanation here.",
        "prompt_deficiency": "Valid prompt deficiency explanation here.",
        "directional_mutation_directive": "Valid directional mutation directive here.",
    }
    with pytest.raises(GradientValidationError):
        parser.validate_semantic_dict(payload)


def test_invalid_json_raises_decode_error():
    parser = DiagnosticGradientParser()
    with pytest.raises(GradientJSONDecodeError):
        parser.parse_semantic("This is not JSON at all.")
