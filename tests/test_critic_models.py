import pytest
from pydantic import ValidationError

from sql_query_planning.critic.models import (
    SemanticDiagnosticGradient,
    PhysicalDiagnosticGradient,
)


def test_semantic_diagnostic_gradient_valid():
    gradient = SemanticDiagnosticGradient(
        failure_symptom="QueryResult mismatch: candidate returned 5 rows while gold query returned 2 rows.",
        root_cause_analysis="Missing WHERE clause predicate filtering active accounts (is_active = true), causing inactive users to be included in aggregate.",
        prompt_deficiency="Operational Directives fail to instruct the model to inspect boolean status flags in the relational schema.",
        directional_mutation_directive="Add explicit directive: 'Always inspect column comments and schema definitions for active/status flags when filtering user entities.'",
    )
    assert gradient.failure_symptom.startswith("QueryResult mismatch")
    assert "Missing WHERE clause" in gradient.root_cause_analysis
    assert "Operational Directives" in gradient.prompt_deficiency
    assert "Add explicit directive" in gradient.directional_mutation_directive
    
    # Test dictionary export
    d = gradient.to_dict()
    assert d["failure_symptom"] == gradient.failure_symptom
    assert d["root_cause_analysis"] == gradient.root_cause_analysis
    assert d["prompt_deficiency"] == gradient.prompt_deficiency
    assert d["directional_mutation_directive"] == gradient.directional_mutation_directive

    # Test formatted textual representation
    text = gradient.to_textual_gradient()
    assert "Failure Symptom:" in text
    assert "Root Cause Analysis:" in text
    assert "Prompt Deficiency:" in text
    assert "Directional Mutation Directive:" in text


def test_semantic_diagnostic_gradient_missing_fields():
    with pytest.raises(ValidationError):
        SemanticDiagnosticGradient(
            failure_symptom="Some error",
            root_cause_analysis="Some cause",
            # missing prompt_deficiency and directional_mutation_directive
        )


def test_physical_diagnostic_gradient_valid():
    gradient = PhysicalDiagnosticGradient(
        performance_symptom="Adaptive Timeout Guard triggered at 120ms (1.2x baseline of 100ms), falling back to baseline unhinted plan.",
        root_cause_analysis="HashJoin on large unindexed fact table caused massive memory spill and disk page reads; baseline NestedLoop with index was faster.",
        prompt_deficiency="Operational Directives unconditionally encourage HashJoin for multi-table queries without checking table cardinality ratios.",
        directional_mutation_directive="Revise physical heuristics: 'Avoid forcing HashJoin when the inner relation has high cardinality and lacks memory buffer headroom; prioritize IndexScan with NestLoop.'",
    )
    assert "Adaptive Timeout Guard" in gradient.performance_symptom
    assert "HashJoin on large unindexed fact table" in gradient.root_cause_analysis
    assert "cardinality ratios" in gradient.prompt_deficiency
    assert "Revise physical heuristics" in gradient.directional_mutation_directive

    d = gradient.to_dict()
    assert d["performance_symptom"] == gradient.performance_symptom
    assert d["root_cause_analysis"] == gradient.root_cause_analysis
    assert d["prompt_deficiency"] == gradient.prompt_deficiency
    assert d["directional_mutation_directive"] == gradient.directional_mutation_directive

    text = gradient.to_textual_gradient()
    assert "Performance Symptom:" in text
    assert "Root Cause Analysis:" in text
    assert "Prompt Deficiency:" in text
    assert "Directional Mutation Directive:" in text


def test_physical_diagnostic_gradient_failure_symptom_alias():
    # Test that failure_symptom can be passed or accessed conforming to ADR-0009
    gradient = PhysicalDiagnosticGradient(
        failure_symptom="Plan regression with high latency delta.",
        root_cause_analysis="Nested loop join was chosen over hash join.",
        prompt_deficiency="Directives lacked join heuristics for large relations.",
        directional_mutation_directive="Instruct model to select HashJoin for joins exceeding 100k rows.",
    )
    assert gradient.performance_symptom == "Plan regression with high latency delta."
    assert gradient.failure_symptom == "Plan regression with high latency delta."

