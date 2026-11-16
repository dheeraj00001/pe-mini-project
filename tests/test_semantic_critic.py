import json
import pytest

from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.critic.models import SemanticDiagnosticGradient
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.generator.models import ExecutionAccuracyResult, SemanticPrompt
from sql_query_planning.optimizer.backend import MockGemmaModelBackend


def test_diagnose_semantic_syntax_compilation_error():
    mock_response = json.dumps({
        "failure_symptom": "PostgreSQL compilation error: column 't.salary' must appear in the GROUP BY clause or be used in an aggregate function.",
        "root_cause_analysis": "SELECT projected an unaggregated column 'salary' while grouping only by 'dept_id', violating standard SQL syntax rules.",
        "prompt_deficiency": "Target prompt operational directives omit explicit instructions on functional dependency rules and group-by projections.",
        "directional_mutation_directive": "Add directive: 'In GROUP BY queries, every column in the SELECT list that is not part of an aggregate expression must be explicitly included in GROUP BY.'",
    })
    backend = MockGemmaModelBackend(responses=[f"```json\n{mock_response}\n```"])
    critic = CriticLLM(model_backend=backend)

    target_prompt = SemanticPrompt(operational_directives="Generate PostgreSQL queries.")
    gradient = critic.diagnose_semantic(
        question="Find average salary per department and the employee salary",
        schema_context="CREATE TABLE employees (emp_id INT, dept_id INT, salary NUMERIC);",
        failed_sql="SELECT dept_id, salary, AVG(salary) FROM employees GROUP BY dept_id;",
        target_prompt=target_prompt,
        execution_error="column 't.salary' must appear in the GROUP BY clause or be used in an aggregate function",
    )

    assert isinstance(gradient, SemanticDiagnosticGradient)
    assert "column 't.salary' must appear in the GROUP BY" in gradient.failure_symptom
    assert "SELECT projected an unaggregated column" in gradient.root_cause_analysis
    assert "operational directives omit explicit instructions" in gradient.prompt_deficiency
    assert "Add directive:" in gradient.directional_mutation_directive


def test_diagnose_semantic_result_mismatch():
    mock_response = json.dumps({
        "failure_symptom": "Tabular result set mismatch: candidate returned 15 rows, but gold benchmark query returned 3 rows.",
        "root_cause_analysis": "Candidate query used LEFT OUTER JOIN instead of INNER JOIN, causing unmatched records with null foreign keys to populate the result.",
        "prompt_deficiency": "The exemplar bank contains a demonstration that improperly defaults to LEFT JOIN when computing strict intersections.",
        "directional_mutation_directive": "Mutate exemplar 1 to explicitly showcase INNER JOIN when asking for entities that must strictly exist in both relations.",
    })
    backend = MockGemmaModelBackend(responses=[mock_response])
    critic = CriticLLM(model_backend=backend)

    cand_result = QueryResult(columns=["name", "dept_name"], rows=[("Alice", "Engineering")] * 15)
    gold_result = QueryResult(columns=["name", "dept_name"], rows=[("Alice", "Engineering")] * 3)
    accuracy_result = ExecutionAccuracyResult(
        is_match=False,
        candidate_row_count=15,
        gold_row_count=3,
        reason="Row count mismatch: candidate=15, gold=3",
    )

    gradient = critic.diagnose_semantic(
        question="List all employees who currently belong to a department",
        schema_context="CREATE TABLE employees (id INT, dept_id INT, name TEXT);\nCREATE TABLE departments (dept_id INT, name TEXT);",
        failed_sql="SELECT e.name, d.name FROM employees e LEFT JOIN departments d ON e.dept_id = d.dept_id;",
        target_prompt="Translate question to SQL.",
        candidate_result=cand_result,
        gold_result=gold_result,
        accuracy_result=accuracy_result,
    )

    assert isinstance(gradient, SemanticDiagnosticGradient)
    assert "candidate returned 15 rows" in gradient.failure_symptom
    assert "LEFT OUTER JOIN instead of INNER JOIN" in gradient.root_cause_analysis
    assert "exemplar bank contains a demonstration" in gradient.prompt_deficiency
    assert "Mutate exemplar 1" in gradient.directional_mutation_directive
