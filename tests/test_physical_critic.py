import json
import pytest

from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.critic.models import PhysicalDiagnosticGradient
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    HintVerificationStatus,
    ParsedHint,
    PhysicalOptimizationResult,
    PhysicalPrompt,
)


def test_diagnose_physical_timeout_guard_fallback():
    mock_response = json.dumps({
        "performance_symptom": "Adaptive Timeout Guard aborted execution after 120ms (exceeding 1.2x baseline of 100ms), forcing fallback to default plan.",
        "root_cause_analysis": "Forced NestedLoop join between large tables without index scan on inner loop caused O(N*M) Cartesian product.",
        "prompt_deficiency": "The operational directives prioritize NestedLoop over HashJoin without checking whether the inner join column has an indexed access path.",
        "directional_mutation_directive": "Add directive: 'Do not force NestLoop join unless the inner relation has a supporting index on the join predicate.'",
    })
    backend = MockGemmaModelBackend(responses=[mock_response])
    critic = CriticLLM(model_backend=backend)

    target_prompt = PhysicalPrompt(operational_directives="Prefer NestLoop for all joins.")
    gradient = critic.diagnose_physical(
        sql="SELECT * FROM orders o JOIN lineitem l ON o.order_id = l.order_id;",
        grounding_context="orders: 150000 rows; lineitem: 600000 rows; No index on lineitem.order_id.",
        baseline_plan="Hash Join (cost=25000.00..45000.00) runtime=85ms",
        actual_plan="Nested Loop (cost=100.00..999999.00) timed out",
        target_prompt=target_prompt,
        timeout_triggered=True,
        latency_delta_ms=35.0,
    )

    assert isinstance(gradient, PhysicalDiagnosticGradient)
    assert "Adaptive Timeout Guard" in gradient.performance_symptom
    assert "NestedLoop join between large tables" in gradient.root_cause_analysis
    assert "operational directives prioritize NestedLoop" in gradient.prompt_deficiency
    assert "Add directive:" in gradient.directional_mutation_directive


def test_diagnose_physical_ignored_hints():
    mock_response = json.dumps({
        "performance_symptom": "Planner silently ignored IndexScan(c cust_idx) hint, running SeqScan instead and yielding 0.95x speedup.",
        "root_cause_analysis": "Hint referenced index 'cust_idx' which does not cover predicate column 'registration_date', so planner rejected hint.",
        "prompt_deficiency": "Directives tell the model to pick any available index without verifying that the index columns match the query filter or join conditions.",
        "directional_mutation_directive": "Mutate operational directives: 'Verify that referenced indexes contain the exact columns evaluated in query WHERE or ON clauses before generating IndexScan hints.'",
    })
    backend = MockGemmaModelBackend(responses=[mock_response])
    critic = CriticLLM(model_backend=backend)

    verif_status = HintVerificationStatus(
        is_verified=False,
        hint_ignored=True,
        ignored_hints=[
            ParsedHint(hint_type="IndexScan", raw_text="IndexScan(c cust_idx)", tables=["c"], indexes=["cust_idx"])
        ],
        diagnostics=["Index 'cust_idx' was not used by planner in final EXPLAIN tree"],
    )

    gradient = critic.diagnose_physical(
        sql="SELECT * FROM customers c WHERE registration_date > '2026-01-01';",
        grounding_context="customers: 500000 rows; Indexes: pk_cust(cust_id), cust_idx(email);",
        baseline_plan="Seq Scan on customers c (cost=0.00..12500.00)",
        actual_plan="Seq Scan on customers c (cost=0.00..12500.00)",
        target_prompt="Select best indexes.",
        verification_status=verif_status,
        speedup_ratio=0.95,
    )

    assert isinstance(gradient, PhysicalDiagnosticGradient)
    assert "Planner silently ignored IndexScan" in gradient.performance_symptom
    assert "does not cover predicate column" in gradient.root_cause_analysis
    assert "Directives tell the model to pick any available index" in gradient.prompt_deficiency
    assert "Mutate operational directives:" in gradient.directional_mutation_directive


def test_diagnose_physical_result_helper():
    mock_response = json.dumps({
        "performance_symptom": "Query runtime increased from 40ms to 210ms (speedup ratio 0.19x) with 12000 additional buffer page reads.",
        "root_cause_analysis": "Forced HashJoin caused memory allocation overflow and temp file disk writes because work_mem was exceeded.",
        "prompt_deficiency": "Exemplars showcase HashJoin on high-cardinality multi-way joins without estimating total hash table memory footprint.",
        "directional_mutation_directive": "Mutate exemplar 3 to demonstrate choosing MergeJoin over HashJoin when joining pre-sorted high-cardinality relations.",
    })
    backend = MockGemmaModelBackend(responses=[mock_response])
    critic = CriticLLM(model_backend=backend)

    result = PhysicalOptimizationResult(
        sql="SELECT * FROM customer c JOIN orders o ON c.cust_id = o.cust_id;",
        clean_hint="/*+ HashJoin(c o) */",
        is_valid=True,
        is_verified=True,
        speedup_ratio=0.19,
        differential_telemetry=DifferentialTelemetry(
            baseline_time_ms=40.0,
            hinted_time_ms=210.0,
            speedup_ratio=0.19,
            runtime_delta_ms=170.0,
            baseline_shared_read_blocks=50,
            hinted_shared_read_blocks=12050,
            shared_read_reduction=-12000,
        ),
    )

    target_prompt = PhysicalPrompt(operational_directives="Always use HashJoin.")
    gradient = critic.diagnose_physical_result(
        result=result,
        target_prompt=target_prompt,
        grounding_context="customer: 200k rows; orders: 2M rows",
        baseline_plan_summary="Nested Loop (cost=0.42..120.00)",
    )

    assert isinstance(gradient, PhysicalDiagnosticGradient)
    assert "speedup ratio 0.19x" in gradient.performance_symptom
    assert "temp file disk writes" in gradient.root_cause_analysis
    assert "Exemplars showcase HashJoin" in gradient.prompt_deficiency
    assert "Mutate exemplar 3" in gradient.directional_mutation_directive
