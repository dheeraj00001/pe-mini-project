import json
import pytest

from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.critic.models import (
    PhysicalDiagnosticGradient,
    SemanticDiagnosticGradient,
)
from sql_query_planning.executor.models import (
    BaselineProfile,
    ExecutionTelemetry,
    QueryResult,
)
from sql_query_planning.generator.models import (
    ExecutionAccuracyResult,
    PromptExemplar,
    SemanticGenerationResult,
    SemanticPrompt,
)
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    HintVerificationStatus,
    ParsedHint,
    PhysicalOptimizationResult,
    PhysicalPrompt,
    PhysicalPromptExemplar,
)


# ==============================================================================
# Golden Fixture 1: PostgreSQL Syntax / Compilation Error Trace
# ==============================================================================
SYNTAX_ERROR_TRACE = {
    "question": "What is the total expenditure and department name for each department?",
    "schema": (
        "CREATE TABLE departments (dept_id INT PRIMARY KEY, name TEXT);\n"
        "CREATE TABLE expenditures (exp_id INT PRIMARY KEY, dept_id INT, amount NUMERIC);"
    ),
    "failed_sql": "SELECT name, SUM(amount) FROM departments JOIN expenditures ON departments.dept_id = expenditures.dept_id WHERE amount > 0;",
    "error": "column 'departments.name' must appear in the GROUP BY clause or be used in an aggregate function",
    "golden_critic_output": json.dumps({
        "failure_symptom": "PostgreSQL compilation error: column 'departments.name' must appear in the GROUP BY clause or be used in an aggregate function.",
        "root_cause_analysis": "The SQL query performs an aggregate SUM(amount) over joined tables but lacks a GROUP BY clause for the unaggregated column 'departments.name'.",
        "prompt_deficiency": "The operational directives state 'aggregate numerical columns' but fail to enforce that non-aggregated SELECT columns require an explicit GROUP BY clause.",
        "directional_mutation_directive": "Add directive: 'Whenever an aggregate function (e.g., SUM, AVG, COUNT) is present alongside non-aggregate columns in SELECT, all non-aggregate columns must be listed in GROUP BY.'",
    }),
}


# ==============================================================================
# Golden Fixture 2: Result Set Mismatch Trace (Spider-style)
# ==============================================================================
RESULT_SET_MISMATCH_TRACE = {
    "question": "Which customers have placed at least 3 orders?",
    "schema": (
        "CREATE TABLE customers (cust_id INT PRIMARY KEY, cust_name TEXT);\n"
        "CREATE TABLE orders (order_id INT PRIMARY KEY, cust_id INT, order_date DATE);"
    ),
    "failed_sql": "SELECT c.cust_name FROM customers c JOIN orders o ON c.cust_id = o.cust_id WHERE count(o.order_id) >= 3 GROUP BY c.cust_name;",
    "candidate_result": QueryResult(columns=["cust_name"], rows=[]),
    "gold_result": QueryResult(columns=["cust_name"], rows=[("Alice",), ("Bob",), ("Charlie",)]),
    "accuracy_details": ExecutionAccuracyResult(
        is_match=False,
        candidate_row_count=0,
        gold_row_count=3,
        reason="Candidate produced 0 rows due to aggregate condition in WHERE instead of HAVING",
        multiset_differences={"missing": [("Alice",), ("Bob",), ("Charlie",)]},
    ),
    "golden_critic_output": json.dumps({
        "failure_symptom": "Result set mismatch: candidate returned 0 rows while gold benchmark returned 3 rows ('Alice', 'Bob', 'Charlie').",
        "root_cause_analysis": "The query incorrectly placed the aggregate count predicate 'count(o.order_id) >= 3' in the WHERE clause instead of a HAVING clause after GROUP BY.",
        "prompt_deficiency": "Exemplar Bank lacks demonstrations showing filtering on aggregate threshold conditions using HAVING clauses.",
        "directional_mutation_directive": "Replace exemplar 1 with an example explicitly demonstrating: 'FILTERING on aggregate values must use HAVING after GROUP BY, never WHERE.'",
    }),
}


# ==============================================================================
# Golden Fixture 3: Adaptive Timeout Guard Fallback Trace
# ==============================================================================
TIMEOUT_FALLBACK_TRACE = {
    "sql": "SELECT * FROM orders o JOIN lineitem l ON o.order_id = l.order_id WHERE l.ship_date > '2026-01-01';",
    "grounding_context": "orders: 500,000 rows; lineitem: 3,000,000 rows; Indexes: pk_orders(order_id), idx_lineitem_ship(ship_date).",
    "baseline_plan": "Hash Join (cost=45000.00..120000.00) actual runtime=110.5ms",
    "actual_plan": None,  # Aborted
    "timeout_triggered": True,
    "latency_delta_ms": 22.1,  # 110.5 * 1.2 = 132.6ms timeout
    "golden_critic_output": json.dumps({
        "performance_symptom": "Adaptive Timeout Guard aborted hinted query at 132.6 ms (1.2x baseline of 110.5 ms) and executed automatic fallback to baseline plan.",
        "root_cause_analysis": "Hint forced NestLoop(o l) on large unindexed inner join, triggering catastrophic O(N*M) row comparisons and CPU timeout.",
        "prompt_deficiency": "Operational directives encourage NestLoop without verifying that the inner relation row estimate is sufficiently small (< 1000 rows).",
        "directional_mutation_directive": "Mutate directive: 'Never force NestLoop when both joining relations exceed 10,000 estimated rows; default to HashJoin or MergeJoin.'",
    }),
}


# ==============================================================================
# Golden Fixture 4: Ignored / Rejected Optimizer Hints Trace
# ==============================================================================
IGNORED_HINTS_TRACE = {
    "sql": "SELECT c.name, o.total FROM customers c JOIN orders o ON c.cust_id = o.cust_id;",
    "grounding_context": "customers: 100,000 rows; orders: 1,000,000 rows; Indexes: pk_cust(cust_id), pk_order(order_id);",
    "hints": "/*+ Leading(o c) IndexScan(c missing_idx) */",
    "verification_status": HintVerificationStatus(
        is_verified=False,
        hint_ignored=True,
        ignored_hints=[
            ParsedHint(
                hint_type="IndexScan",
                raw_text="IndexScan(c missing_idx)",
                tables=["c"],
                indexes=["missing_idx"],
            )
        ],
        diagnostics=["PostgreSQL planner ignored hint IndexScan(c missing_idx) because index 'missing_idx' does not exist in catalog."],
    ),
    "golden_critic_output": json.dumps({
        "performance_symptom": "PostgreSQL planner silently ignored hint 'IndexScan(c missing_idx)', falling back to unhinted SeqScan with 0.88x speedup.",
        "root_cause_analysis": "The hint specified non-existent index 'missing_idx' on relation 'c', violating catalog index existence constraints.",
        "prompt_deficiency": "Physical planning prompt lacks strict instruction to only select indexes explicitly listed in the Relational Grounding Context.",
        "directional_mutation_directive": "Add directive: 'Strictly cross-check index names against the Provided Index Catalog before generating IndexScan directives; never invent index names.'",
    }),
}


def test_golden_trace_syntax_error():
    fixture = SYNTAX_ERROR_TRACE
    backend = MockGemmaModelBackend(responses=[f"```json\n{fixture['golden_critic_output']}\n```"])
    critic = CriticLLM(model_backend=backend)

    prompt = SemanticPrompt(operational_directives="Write valid SQL queries.")
    gradient = critic.diagnose_semantic(
        question=fixture["question"],
        schema_context=fixture["schema"],
        failed_sql=fixture["failed_sql"],
        target_prompt=prompt,
        execution_error=fixture["error"],
    )

    assert isinstance(gradient, SemanticDiagnosticGradient)
    assert "column 'departments.name' must appear in the GROUP BY" in gradient.failure_symptom
    assert "lacks a GROUP BY clause" in gradient.root_cause_analysis
    assert "operational directives state 'aggregate numerical columns'" in gradient.prompt_deficiency
    assert "Whenever an aggregate function" in gradient.directional_mutation_directive

    d = gradient.to_dict()
    assert all(k in d for k in ["failure_symptom", "root_cause_analysis", "prompt_deficiency", "directional_mutation_directive"])


def test_golden_trace_result_set_mismatch():
    fixture = RESULT_SET_MISMATCH_TRACE
    backend = MockGemmaModelBackend(responses=[fixture["golden_critic_output"]])
    critic = CriticLLM(model_backend=backend)

    prompt = SemanticPrompt(
        operational_directives="Answer queries accurately.",
        exemplars=[PromptExemplar(question="demo", sql="SELECT 1;")],
    )

    gen_result = SemanticGenerationResult(
        generated_sql=fixture["failed_sql"],
        is_valid_syntax=True,
        is_valid_schema=True,
        is_executable=True,
        execution_result=fixture["candidate_result"],
        gold_result=fixture["gold_result"],
        execution_accuracy=0.0,
        accuracy_details=fixture["accuracy_details"],
    )

    gradient = critic.diagnose_semantic_result(
        result=gen_result,
        target_prompt=prompt,
        question=fixture["question"],
        schema_context=fixture["schema"],
    )

    assert isinstance(gradient, SemanticDiagnosticGradient)
    assert "candidate returned 0 rows while gold benchmark returned 3 rows" in gradient.failure_symptom
    assert "HAVING clause after GROUP BY" in gradient.root_cause_analysis
    assert "Exemplar Bank lacks demonstrations" in gradient.prompt_deficiency
    assert "Replace exemplar 1 with an example explicitly demonstrating" in gradient.directional_mutation_directive


def test_golden_trace_timeout_fallback():
    fixture = TIMEOUT_FALLBACK_TRACE
    backend = MockGemmaModelBackend(responses=[f"```json\n{fixture['golden_critic_output']}\n```"])
    critic = CriticLLM(model_backend=backend)

    prompt = PhysicalPrompt(operational_directives="Use NestLoop for joins.")
    gradient = critic.diagnose_physical(
        sql=fixture["sql"],
        grounding_context=fixture["grounding_context"],
        baseline_plan=fixture["baseline_plan"],
        actual_plan=fixture["actual_plan"],
        target_prompt=prompt,
        timeout_triggered=fixture["timeout_triggered"],
        latency_delta_ms=fixture["latency_delta_ms"],
    )

    assert isinstance(gradient, PhysicalDiagnosticGradient)
    assert "Adaptive Timeout Guard aborted hinted query" in gradient.performance_symptom
    assert "catastrophic O(N*M) row comparisons" in gradient.root_cause_analysis
    assert "Operational directives encourage NestLoop" in gradient.prompt_deficiency
    assert "Never force NestLoop when both joining relations exceed 10,000" in gradient.directional_mutation_directive


def test_golden_trace_ignored_hints():
    fixture = IGNORED_HINTS_TRACE
    backend = MockGemmaModelBackend(responses=[fixture["golden_critic_output"]])
    critic = CriticLLM(model_backend=backend)

    opt_result = PhysicalOptimizationResult(
        sql=fixture["sql"],
        clean_hint=fixture["hints"],
        is_valid=True,
        is_verified=False,
        verification_status=fixture["verification_status"],
        speedup_ratio=0.88,
    )

    gradient = critic.diagnose_physical_result(
        result=opt_result,
        target_prompt=PhysicalPrompt(operational_directives="Choose best hints."),
        grounding_context=fixture["grounding_context"],
    )

    assert isinstance(gradient, PhysicalDiagnosticGradient)
    assert "silently ignored hint 'IndexScan(c missing_idx)'" in gradient.performance_symptom
    assert "non-existent index 'missing_idx'" in gradient.root_cause_analysis
    assert "Physical planning prompt lacks strict instruction" in gradient.prompt_deficiency
    assert "Strictly cross-check index names against the Provided Index Catalog" in gradient.directional_mutation_directive
