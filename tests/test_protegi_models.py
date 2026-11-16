import pytest
from pydantic import ValidationError

from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.optimizer.models import PhysicalPrompt, PhysicalPromptExemplar
from sql_query_planning.protegi.models import (
    OptimizationPhase,
    PromptCandidate,
)


def test_prompt_candidate_creation_default_fields():
    candidate = PromptCandidate(
        operational_directives="Always join on foreign keys and use column aliases.",
        exemplar_bank=[
            {"question": "How many users?", "sql": "SELECT count(*) FROM users;"}
        ],
    )
    assert candidate.id is not None
    assert len(candidate.id) > 0
    assert candidate.operational_directives == "Always join on foreign keys and use column aliases."
    assert len(candidate.exemplar_bank) == 1
    assert candidate.generation == 0
    assert candidate.parent_id is None
    assert candidate.mutation_directive is None
    assert candidate.eval_count == 0
    assert candidate.cumulative_reward == 0.0
    assert candidate.mean_reward == 0.0
    assert candidate.ucb_score is None
    assert candidate.phase == OptimizationPhase.SEMANTIC


def test_prompt_candidate_validation_empty_directives():
    with pytest.raises(ValidationError):
        PromptCandidate(
            operational_directives="   ",
            exemplar_bank=[],
        )


def test_prompt_candidate_reward_update():
    candidate = PromptCandidate(
        operational_directives="Rule 1: Always filter active records.",
    )
    candidate.record_reward(0.8)
    assert candidate.eval_count == 1
    assert candidate.cumulative_reward == pytest.approx(0.8)
    assert candidate.mean_reward == pytest.approx(0.8)

    candidate.record_reward(0.6)
    assert candidate.eval_count == 2
    assert candidate.cumulative_reward == pytest.approx(1.4)
    assert candidate.mean_reward == pytest.approx(0.7)


def test_prompt_candidate_from_and_to_semantic_prompt():
    semantic_prompt = SemanticPrompt(
        operational_directives="Emit strictly valid SQL using schema table identifiers.",
        exemplars=[
            PromptExemplar(
                question="Find active customers.",
                sql="SELECT * FROM customers WHERE active = true;",
                explanation="Filter active boolean.",
            )
        ],
    )
    candidate = PromptCandidate.from_semantic_prompt(semantic_prompt, candidate_id="cand_sem_1")
    assert candidate.id == "cand_sem_1"
    assert candidate.operational_directives == semantic_prompt.operational_directives
    assert len(candidate.exemplar_bank) == 1
    assert candidate.phase == OptimizationPhase.SEMANTIC

    # Roundtrip conversion back to SemanticPrompt
    converted_back = candidate.to_semantic_prompt()
    assert isinstance(converted_back, SemanticPrompt)
    assert converted_back.operational_directives == candidate.operational_directives
    assert len(converted_back.exemplars) == 1
    assert converted_back.exemplars[0].question == "Find active customers."
    assert converted_back.exemplars[0].sql == "SELECT * FROM customers WHERE active = true;"


def test_prompt_candidate_from_and_to_physical_prompt():
    physical_prompt = PhysicalPrompt(
        operational_directives="Prioritize IndexScan when filtering on high-cardinality primary keys.",
        exemplars=[
            PhysicalPromptExemplar(
                sql="SELECT * FROM orders WHERE id = 42;",
                baseline_plan_summary="SeqScan on orders",
                hints="/*+ IndexScan(orders pk_orders) */",
                explanation="Direct index lookup",
            )
        ],
    )
    candidate = PromptCandidate.from_physical_prompt(physical_prompt, candidate_id="cand_phys_1")
    assert candidate.id == "cand_phys_1"
    assert candidate.operational_directives == physical_prompt.operational_directives
    assert len(candidate.exemplar_bank) == 1
    assert candidate.phase == OptimizationPhase.PHYSICAL

    # Roundtrip conversion back to PhysicalPrompt
    converted_back = candidate.to_physical_prompt()
    assert isinstance(converted_back, PhysicalPrompt)
    assert converted_back.operational_directives == candidate.operational_directives
    assert len(converted_back.exemplars) == 1
    assert converted_back.exemplars[0].hints == "/*+ IndexScan(orders pk_orders) */"


def test_prompt_candidate_lineage():
    parent = PromptCandidate(
        id="cand_root",
        operational_directives="Base directives",
        exemplar_bank=[],
        generation=0,
    )
    child = PromptCandidate(
        id="cand_child",
        operational_directives="Mutated directives",
        exemplar_bank=[],
        generation=1,
        parent_id=parent.id,
        lineage=[parent.id],
        mutation_directive="Add index scan rules",
    )
    assert child.parent_id == "cand_root"
    assert child.lineage == ["cand_root"]
    assert child.generation == 1
