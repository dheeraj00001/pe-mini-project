import json
from pathlib import Path
import pytest

from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.generator.models import ExecutionAccuracyResult, PromptExemplar, SemanticPrompt
from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    HintVerificationStatus,
    PhysicalOptimizationResult,
    PhysicalPrompt,
)
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import PromptMutationEngine
from sql_query_planning.protegi.optimizer import OptimizationStepResult, ProTeGiOptimizer


def test_protegi_optimizer_initialization():
    optimizer = ProTeGiOptimizer(beam_width=4, expansion_factor=3)
    prompt = SemanticPrompt(operational_directives="Base directives")
    optimizer.initialize(prompt, phase=OptimizationPhase.SEMANTIC)

    assert len(optimizer.beam_pool.candidates) == 1
    assert optimizer.beam_pool.candidates[0].phase == OptimizationPhase.SEMANTIC
    assert optimizer.current_step == 0


def test_protegi_optimizer_single_step_semantic(tmp_path):
    trace_file = tmp_path / "step_trace.jsonl"
    
    mock_mutation_json = json.dumps({
        "mutated_variants": [
            {"operational_directives": "Mutated directive v1", "mutation_directive": "Add FK join rule"},
            {"operational_directives": "Mutated directive v2", "mutation_directive": "Add group by rule"},
            {"operational_directives": "Mutated directive v3", "mutation_directive": "Add alias rule"},
        ]
    })
    backend = MockGemmaModelBackend(responses=[mock_mutation_json])
    mutation_engine = PromptMutationEngine(model_backend=backend)
    
    optimizer = ProTeGiOptimizer(
        mutation_engine=mutation_engine,
        beam_width=4,
        expansion_factor=3,
        trace_file=trace_file,
    )
    seed = PromptCandidate(
        id="c_root",
        operational_directives="Root directives",
        phase=OptimizationPhase.SEMANTIC,
    )
    optimizer.initialize([seed], phase=OptimizationPhase.SEMANTIC)

    # Mini-batch of 4 items
    mini_batch = ["item1", "item2", "item3", "item4"]

    # Mock eval function returning accuracy results per candidate
    def mock_eval_fn(candidate: PromptCandidate, batch: list[str]) -> list[ExecutionAccuracyResult]:
        if "v1" in candidate.operational_directives:
            return [ExecutionAccuracyResult(is_match=True) for _ in batch] # 1.0
        elif "v2" in candidate.operational_directives:
            return [ExecutionAccuracyResult(is_match=(i % 2 == 0)) for i in range(len(batch))] # 0.5
        else:
            return [ExecutionAccuracyResult(is_match=False) for _ in batch] # 0.0

    step_result = optimizer.step(
        mini_batch=mini_batch,
        evaluate_fn=mock_eval_fn,
        phase=OptimizationPhase.SEMANTIC,
        retain_parents=True,
    )

    assert isinstance(step_result, OptimizationStepResult)
    assert step_result.step == 1
    assert step_result.phase == OptimizationPhase.SEMANTIC
    assert len(step_result.active_beam) <= 4
    assert step_result.best_candidate is not None
    assert "Mutated directive v1" in step_result.best_candidate.operational_directives
    assert step_result.best_candidate.mean_reward == pytest.approx(1.0)
    assert trace_file.exists()


def test_protegi_optimizer_multi_step_semantic():
    mock_mutation_json = json.dumps({
        "mutated_variants": [
            {"operational_directives": "Superior directives vA", "mutation_directive": "High accuracy"},
            {"operational_directives": "Inferior directives vB", "mutation_directive": "Low accuracy"},
            {"operational_directives": "Average directives vC", "mutation_directive": "Mid accuracy"},
        ]
    })
    backend = MockGemmaModelBackend(responses=[mock_mutation_json, mock_mutation_json])
    mutation_engine = PromptMutationEngine(model_backend=backend)
    
    optimizer = ProTeGiOptimizer(
        mutation_engine=mutation_engine,
        beam_width=4,
        expansion_factor=3,
    )
    seed = PromptCandidate(id="seed", operational_directives="Seed directives")
    optimizer.initialize(seed, phase=OptimizationPhase.SEMANTIC)

    batches = [["q1", "q2"], ["q3", "q4"]]

    def mock_eval_fn(candidate: PromptCandidate, batch: list[str]) -> list[ExecutionAccuracyResult]:
        if "Superior" in candidate.operational_directives:
            return [ExecutionAccuracyResult(is_match=True), ExecutionAccuracyResult(is_match=True)]
        return [ExecutionAccuracyResult(is_match=False), ExecutionAccuracyResult(is_match=True)]

    best_candidate = optimizer.optimize(
        batches=batches,
        evaluate_fn=mock_eval_fn,
        phase=OptimizationPhase.SEMANTIC,
    )

    assert "Superior" in best_candidate.operational_directives
    assert best_candidate.mean_reward == pytest.approx(1.0)
    assert optimizer.current_step == 2


def test_protegi_optimizer_physical_step():
    mock_mutation_json = json.dumps({
        "mutated_variants": [
            {"operational_directives": "Physical directives with hash join", "mutation_directive": "Force hash join"},
            {"operational_directives": "Physical directives with index scan", "mutation_directive": "Force index scan"},
            {"operational_directives": "Physical directives with merge join", "mutation_directive": "Force merge join"},
        ]
    })
    backend = MockGemmaModelBackend(responses=[mock_mutation_json])
    mutation_engine = PromptMutationEngine(model_backend=backend)
    
    optimizer = ProTeGiOptimizer(
        mutation_engine=mutation_engine,
        beam_width=4,
        expansion_factor=3,
    )
    phys_prompt = PhysicalPrompt(operational_directives="Base physical heuristics")
    optimizer.initialize(phys_prompt, phase=OptimizationPhase.PHYSICAL)

    def mock_eval_fn(candidate: PromptCandidate, batch: list[str]) -> list[dict]:
        if "index scan" in candidate.operational_directives:
            # 2.0x speedup
            return [
                {"ex": 1.0, "verified": True, "base_t": 100.0, "hint_t": 50.0, "timed_out": False},
                {"ex": 1.0, "verified": True, "base_t": 80.0, "hint_t": 40.0, "timed_out": False},
            ]
        elif "hash join" in candidate.operational_directives:
            # Regression: 0.0 reward
            return [
                {"ex": 1.0, "verified": True, "base_t": 100.0, "hint_t": 150.0, "timed_out": False},
                {"ex": 1.0, "verified": True, "base_t": 80.0, "hint_t": 90.0, "timed_out": False},
            ]
        else:
            return [{"ex": 0.0, "verified": False, "base_t": 100.0, "hint_t": 100.0, "timed_out": False}]

    step_result = optimizer.step(
        mini_batch=["q1", "q2"],
        evaluate_fn=mock_eval_fn,
        phase=OptimizationPhase.PHYSICAL,
    )

    assert step_result.phase == OptimizationPhase.PHYSICAL
    assert step_result.best_candidate is not None
    assert "index scan" in step_result.best_candidate.operational_directives
    assert step_result.best_candidate.mean_reward == pytest.approx(2.0)


def test_protegi_optimizer_critic_llm_failure_diagnosis():
    # Critic LLM produces structured diagnostic gradient
    critic_response_json = json.dumps({
        "failure_symptom": "Query returned mismatched row count (0 instead of 3).",
        "root_cause_analysis": "Missing join predicate between departments and employees.",
        "prompt_deficiency": "Operational Directives do not emphasize explicit multi-table JOIN conditions.",
        "directional_mutation_directive": "Add rule: Always match foreign key to primary key in multi-table queries.",
    })
    critic_backend = MockGemmaModelBackend(responses=[critic_response_json])
    critic = CriticLLM(model_backend=critic_backend)

    mock_mutation_json = json.dumps({
        "mutated_variants": [
            {
                "operational_directives": "Updated directives with explicit foreign key join rule.",
                "mutation_directive": "Add rule: Always match foreign key to primary key.",
            },
            {
                "operational_directives": "Updated directives variant 2.",
                "mutation_directive": "Directive 2",
            },
            {
                "operational_directives": "Updated directives variant 3.",
                "mutation_directive": "Directive 3",
            },
        ]
    })
    optimizer_backend = MockGemmaModelBackend(responses=[mock_mutation_json])
    mutation_engine = PromptMutationEngine(model_backend=optimizer_backend)

    optimizer = ProTeGiOptimizer(
        critic_llm=critic,
        mutation_engine=mutation_engine,
        beam_width=4,
        expansion_factor=3,
    )
    seed = PromptCandidate(
        id="cand_init",
        operational_directives="Base directives without join rule",
        phase=OptimizationPhase.SEMANTIC,
    )
    optimizer.initialize(seed, phase=OptimizationPhase.SEMANTIC)

    # Simulated failures passed to step
    failures = [
        {
            "question": "List department employees",
            "schema_context": "TABLE employees(id, dept_id); TABLE departments(id);",
            "candidate_sql": "SELECT * FROM employees, departments",
            "failure_signal": "Cartesian product result mismatch",
        }
    ]

    def mock_eval_fn(cand: PromptCandidate, batch: list[str]) -> list[ExecutionAccuracyResult]:
        if "explicit foreign key" in cand.operational_directives:
            return [ExecutionAccuracyResult(is_match=True)]
        return [ExecutionAccuracyResult(is_match=False)]

    step_result = optimizer.step(
        mini_batch=["q1"],
        evaluate_fn=mock_eval_fn,
        phase=OptimizationPhase.SEMANTIC,
        evaluation_failures=failures,
    )

    assert step_result.diagnostic_gradients_count == 1
    assert "explicit foreign key" in step_result.best_candidate.operational_directives
    assert len(step_result.best_candidate.reward_history) == 1
    assert step_result.best_candidate.reward_history[0] == 1.0
