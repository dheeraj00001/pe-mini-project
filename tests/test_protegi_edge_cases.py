import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from sql_query_planning.critic.models import PhysicalDiagnosticGradient, SemanticDiagnosticGradient
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.models import PhysicalPromptExemplar
from sql_query_planning.protegi.bandit import (
    calculate_ucb_score,
    prune_candidates,
    rank_candidates_by_ucb,
)
from sql_query_planning.protegi.beam_pool import BeamPool
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import (
    MutationPromptFormatter,
    MutationResponseParser,
    PromptMutationEngine,
)
from sql_query_planning.protegi.optimizer import ProTeGiOptimizer
from sql_query_planning.protegi.rewards import (
    compute_physical_evaluation_reward,
    compute_physical_reward,
    compute_semantic_accuracy_reward,
    compute_semantic_reward,
)


def test_prompt_candidate_whitespace_stripping():
    candidate = PromptCandidate(
        operational_directives="   \nDirectives with whitespace\t  \n",
        exemplar_bank=[],
    )
    assert candidate.operational_directives == "Directives with whitespace"


def test_prompt_candidate_convert_exemplar_objects_and_dicts():
    # Test dictionary exemplars converting to SemanticPrompt
    candidate = PromptCandidate(
        operational_directives="Directives",
        exemplar_bank=[
            {"question": "Q1", "sql": "SELECT 1;", "explanation": "test"},
            PromptExemplar(question="Q2", sql="SELECT 2;"),
        ],
    )
    sem_prompt = candidate.to_semantic_prompt()
    assert len(sem_prompt.exemplars) == 2
    assert sem_prompt.exemplars[0].question == "Q1"
    assert sem_prompt.exemplars[1].question == "Q2"


def test_prompt_candidate_convert_physical_exemplar_dicts():
    candidate = PromptCandidate(
        operational_directives="Directives",
        exemplar_bank=[
            {"sql": "SELECT 1;", "hints": "/*+ IndexScan(t) */", "baseline_plan_summary": "SeqScan"},
            PhysicalPromptExemplar(sql="SELECT 2;", hints="/*+ HashJoin(a b) */"),
        ],
        phase=OptimizationPhase.PHYSICAL,
    )
    phys_prompt = candidate.to_physical_prompt()
    assert len(phys_prompt.exemplars) == 2
    assert phys_prompt.exemplars[0].baseline_plan_summary == "SeqScan"
    assert phys_prompt.exemplars[1].hints == "/*+ HashJoin(a b) */"


def test_rewards_boundary_conditions():
    # None baseline or hinted latency returns 0.0
    assert compute_physical_evaluation_reward(1.0, True, None, 50.0) == 0.0
    assert compute_physical_evaluation_reward(1.0, True, 100.0, None) == 0.0

    # Negative or zero baseline latency returns 0.0
    assert compute_physical_evaluation_reward(1.0, True, 0.0, 50.0) == 0.0
    assert compute_physical_evaluation_reward(1.0, True, -10.0, 50.0) == 0.0

    # Hinted latency <= 0 with positive baseline returns max_speedup
    assert compute_physical_evaluation_reward(1.0, True, 100.0, 0.0, max_speedup=15.0) == 15.0

    # Equal latency (neutral speedup, no regression) returns 1.0
    assert compute_physical_evaluation_reward(1.0, True, 100.0, 100.0) == 1.0

    # Plan regression (hinted latency strictly slower than baseline) returns 0.0
    assert compute_physical_evaluation_reward(1.0, True, 100.0, 110.0) == 0.0

    # Ignored hint returns 0.0
    assert compute_physical_evaluation_reward(1.0, True, 100.0, 50.0, hint_ignored=True) == 0.0

    # Empty batch returns 0.0
    assert compute_physical_reward([]) == 0.0
    assert compute_semantic_reward([]) == 0.0


def test_bandit_empty_and_small_candidates():
    assert rank_candidates_by_ucb([]) == []
    active, pruned = prune_candidates([], beam_width=4)
    assert active == []
    assert pruned == []

    # Fewer candidates than beam_width
    cand = PromptCandidate(operational_directives="Solo")
    cand.record_reward(0.9)
    active, pruned = prune_candidates([cand], beam_width=4)
    assert len(active) == 1
    assert len(pruned) == 0


def test_mutation_engine_malformed_json_fallback():
    parser = MutationResponseParser()
    parent = PromptCandidate(
        id="cand_parent",
        operational_directives="Base directives for fallback test",
        generation=1,
    )
    # Output is completely malformed text without JSON
    malformed_output = "I cannot fulfill this request as JSON. Here is some text."
    variants = parser.parse(malformed_output, parent_candidate=parent, target_k=3)

    # Should synthesize 3 valid variants without throwing
    assert len(variants) == 3
    for v in variants:
        assert v.parent_id == "cand_parent"
        assert v.generation == 2
        assert "Base directives for fallback test" in v.operational_directives


def test_mutation_engine_empty_gradients():
    backend = MockGemmaModelBackend(responses=[
        json.dumps({
            "mutated_variants": [
                {"operational_directives": "Var 1", "mutation_directive": "Mut 1"},
                {"operational_directives": "Var 2", "mutation_directive": "Mut 2"},
                {"operational_directives": "Var 3", "mutation_directive": "Mut 3"},
            ]
        })
    ])
    engine = PromptMutationEngine(model_backend=backend)
    parent = PromptCandidate(operational_directives="Directives")
    variants = engine.mutate(parent_candidate=parent, diagnostic_gradients=[], k=3)
    assert len(variants) == 3


def test_protegi_optimizer_uninitialized_error():
    optimizer = ProTeGiOptimizer()
    with pytest.raises(ValueError, match="beam pool is empty"):
        optimizer.step(mini_batch=["q1"], evaluate_fn=lambda c, b: [])


def test_protegi_optimizer_nested_trace_dir_creation(tmp_path):
    trace_path = tmp_path / "deep" / "nested" / "dir" / "trace.jsonl"
    optimizer = ProTeGiOptimizer(trace_file=trace_path)
    prompt = SemanticPrompt(operational_directives="Directives")
    optimizer.initialize(prompt)
    step_result = optimizer.step(
        mini_batch=["q1"],
        evaluate_fn=lambda c, b: [True],
    )
    assert trace_path.exists()
    assert len(optimizer.tracer.get_history()) > 0
