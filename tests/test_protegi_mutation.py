import json
import pytest

from sql_query_planning.critic.models import (
    PhysicalDiagnosticGradient,
    SemanticDiagnosticGradient,
)
from sql_query_planning.generator.models import PromptExemplar
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import (
    MutationPromptFormatter,
    MutationResponseParser,
    PromptMutationEngine,
)


def test_mutation_prompt_formatter_semantic():
    formatter = MutationPromptFormatter()
    parent = PromptCandidate(
        id="cand_root",
        operational_directives="Rule A: Use inner joins.",
        exemplar_bank=[
            {"question": "List users", "sql": "SELECT * FROM users;"}
        ],
        phase=OptimizationPhase.SEMANTIC,
    )
    gradients = [
        SemanticDiagnosticGradient(
            failure_symptom="Mismatch in row count: null foreign keys omitted.",
            root_cause_analysis="Candidate generated INNER JOIN instead of LEFT JOIN.",
            prompt_deficiency="Directives unconditionally require inner joins.",
            directional_mutation_directive="Instruct model to use LEFT JOIN when optional relations or null foreign keys are involved.",
        )
    ]

    prompt_str = formatter.format(parent, gradients, k=3)
    assert "Rule A: Use inner joins." in prompt_str
    assert "Candidate generated INNER JOIN instead of LEFT JOIN" in prompt_str
    assert "Instruct model to use LEFT JOIN" in prompt_str
    assert "Generate 3 distinct mutated prompt variants" in prompt_str


def test_mutation_prompt_formatter_physical():
    formatter = MutationPromptFormatter()
    parent = PromptCandidate(
        id="cand_phys_root",
        operational_directives="Always force HashJoin for joins.",
        exemplar_bank=[],
        phase=OptimizationPhase.PHYSICAL,
    )
    gradients = [
        PhysicalDiagnosticGradient(
            performance_symptom="Query timed out due to disk memory spill.",
            root_cause_analysis="HashJoin on large unindexed table caused excessive workmem spill.",
            prompt_deficiency="Directives force HashJoin regardless of table cardinality.",
            directional_mutation_directive="Instruct model to inspect table row count and select NestLoop with IndexScan when inner table has index.",
        )
    ]

    prompt_str = formatter.format(parent, gradients, k=3)
    assert "cand_phys_root" in prompt_str
    assert "Always force HashJoin for joins." in prompt_str
    assert "Query timed out due to disk memory spill" in prompt_str
    assert "select NestLoop with IndexScan" in prompt_str


def test_mutation_response_parser_valid_json():
    parser = MutationResponseParser()
    parent = PromptCandidate(
        id="parent_1",
        operational_directives="Base directives.",
        exemplar_bank=[{"question": "Q1", "sql": "SQL1"}],
        generation=0,
        lineage=[],
    )

    raw_response = json.dumps({
        "mutated_variants": [
            {
                "operational_directives": "Mutated directives variant 1: added left join heuristic.",
                "mutation_directive": "Added left join rule.",
                "exemplars": [{"question": "Q1", "sql": "SELECT * FROM users LEFT JOIN orders;"}],
            },
            {
                "operational_directives": "Mutated directives variant 2: emphasis on null checks.",
                "mutation_directive": "Added null check rule.",
                "exemplars": [{"question": "Q1", "sql": "SQL1"}],
            },
            {
                "operational_directives": "Mutated directives variant 3: strict filter ordering.",
                "mutation_directive": "Added filter ordering.",
                "exemplars": [{"question": "Q1", "sql": "SQL1"}],
            },
        ]
    })

    variants = parser.parse(raw_response, parent_candidate=parent, target_k=3)
    assert len(variants) == 3
    for idx, v in enumerate(variants):
        assert v.parent_id == "parent_1"
        assert v.generation == 1
        assert v.lineage == ["parent_1"]
        assert len(v.operational_directives) > 10
        assert v.mutation_directive is not None


def test_mutation_response_parser_with_markdown_fences():
    parser = MutationResponseParser()
    parent = PromptCandidate(
        id="parent_2",
        operational_directives="Base directives.",
        generation=2,
        lineage=["root", "parent_1"],
    )

    raw_response = """```json
    {
        "mutated_variants": [
            {
                "operational_directives": "Variant 1 with fenced JSON.",
                "mutation_directive": "Directive 1"
            },
            {
                "operational_directives": "Variant 2 with fenced JSON.",
                "mutation_directive": "Directive 2"
            },
            {
                "operational_directives": "Variant 3 with fenced JSON.",
                "mutation_directive": "Directive 3"
            }
        ]
    }
    ```"""

    variants = parser.parse(raw_response, parent_candidate=parent, target_k=3)
    assert len(variants) == 3
    assert variants[0].generation == 3
    assert variants[0].lineage == ["root", "parent_1", "parent_2"]
    assert "Variant 1 with fenced JSON" in variants[0].operational_directives


def test_prompt_mutation_engine_end_to_end():
    mock_variants_json = json.dumps({
        "mutated_variants": [
            {
                "operational_directives": "Mutated directive A: prioritize index scan.",
                "mutation_directive": "Directives mutation for index scans.",
            },
            {
                "operational_directives": "Mutated directive B: prioritize merge join on sorted keys.",
                "mutation_directive": "Directives mutation for merge join.",
            },
            {
                "operational_directives": "Mutated directive C: combined access path heuristic.",
                "mutation_directive": "Joint heuristics mutation.",
            },
        ]
    })
    backend = MockGemmaModelBackend(responses=[mock_variants_json])
    engine = PromptMutationEngine(model_backend=backend)

    parent = PromptCandidate(
        id="cand_root",
        operational_directives="Base optimizer directives.",
        exemplar_bank=[{"sql": "SELECT 1;", "hints": "/*+ SeqScan(t) */"}],
        phase=OptimizationPhase.PHYSICAL,
    )
    gradients = [
        PhysicalDiagnosticGradient(
            performance_symptom="Slow query execution with SeqScan.",
            root_cause_analysis="SeqScan on 1M rows table instead of IndexScan.",
            prompt_deficiency="Directives lack index preference rules.",
            directional_mutation_directive="Instruct model to check index catalog.",
        )
    ]

    mutated_candidates = engine.mutate(parent_candidate=parent, diagnostic_gradients=gradients, k=3)

    assert len(mutated_candidates) == 3
    assert mutated_candidates[0].phase == OptimizationPhase.PHYSICAL
    assert mutated_candidates[0].parent_id == "cand_root"
    assert mutated_candidates[0].generation == 1
    assert "prioritize index scan" in mutated_candidates[0].operational_directives
    # Verifies exemplars were inherited from parent when not overwritten
    assert len(mutated_candidates[0].exemplar_bank) == 1
