import json
import pytest

from sql_query_planning.optimizer.backend import MockGemmaModelBackend
from sql_query_planning.protegi.beam_pool import BeamPool
from sql_query_planning.protegi.lineage import LineageTracer
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import PromptMutationEngine


def test_beam_pool_initialization():
    cand1 = PromptCandidate(id="p1", operational_directives="Directives 1")
    cand2 = PromptCandidate(id="p2", operational_directives="Directives 2")
    pool = BeamPool(beam_width=4, expansion_factor=3)
    pool.initialize_pool([cand1, cand2])

    assert len(pool.candidates) == 2
    assert pool.candidates[0].id == "p1"
    assert pool.candidates[1].id == "p2"
    assert pool.generation == 0
    assert pool.total_evaluations == 0


def test_beam_pool_expansion():
    # Mock backend produces JSON variants
    mock_json = json.dumps({
        "mutated_variants": [
            {"operational_directives": "Mutated directive 1", "mutation_directive": "Mut 1"},
            {"operational_directives": "Mutated directive 2", "mutation_directive": "Mut 2"},
            {"operational_directives": "Mutated directive 3", "mutation_directive": "Mut 3"},
        ]
    })
    backend = MockGemmaModelBackend(responses=[mock_json])
    mutation_engine = PromptMutationEngine(model_backend=backend)

    cand1 = PromptCandidate(id="p1", operational_directives="Base 1")
    cand2 = PromptCandidate(id="p2", operational_directives="Base 2")
    cand3 = PromptCandidate(id="p3", operational_directives="Base 3")
    cand4 = PromptCandidate(id="p4", operational_directives="Base 4")

    pool = BeamPool(beam_width=4, expansion_factor=3)
    pool.initialize_pool([cand1, cand2, cand3, cand4])

    expanded = pool.expand(mutation_engine=mutation_engine)
    # 4 parents * 3 variants = 12 expanded candidates
    assert len(expanded) == 12
    for child in expanded:
        assert child.generation == 1
        assert child.parent_id in ["p1", "p2", "p3", "p4"]


def test_beam_pool_evaluate_and_prune():
    pool = BeamPool(beam_width=4, expansion_factor=3)
    cand_root = PromptCandidate(id="p_root", operational_directives="Base directives")
    pool.initialize_pool([cand_root])

    # Create 12 candidates to evaluate
    pool_candidates: list[PromptCandidate] = []
    for i in range(12):
        c = PromptCandidate(
            id=f"c_{i}",
            operational_directives=f"Variant directives {i}",
            parent_id="p_root",
            generation=1,
        )
        pool_candidates.append(c)

    # Mock evaluation function: gives reward based on candidate index
    rewards = {f"c_{i}": 0.05 * i for i in range(12)}
    active_beam, pruned = pool.evaluate_and_prune(
        candidates=pool_candidates,
        eval_fn=lambda cand: rewards[cand.id],
    )

    assert len(active_beam) == 4
    assert len(pruned) == 8
    assert len(pool.candidates) == 4
    assert pool.generation == 1
    assert pool.total_evaluations == 12

    # Best candidate should be the one with the highest reward (c_11)
    best = pool.get_best_candidate()
    assert best.id == "c_11"
    assert best.mean_reward == pytest.approx(0.55)


def test_lineage_tracer_jsonl_export(tmp_path):
    trace_path = tmp_path / "optimization_trace.jsonl"
    tracer = LineageTracer(trace_file=trace_path)

    cand1 = PromptCandidate(
        id="c1",
        operational_directives="Directives 1",
        generation=0,
    )
    cand1.record_reward(0.85)

    cand2 = PromptCandidate(
        id="c2",
        operational_directives="Directives 2",
        parent_id="c1",
        lineage=["c1"],
        generation=1,
        mutation_directive="Added foreign key join rule",
    )
    cand2.record_reward(0.95)

    tracer.record_step(
        step=1,
        phase=OptimizationPhase.SEMANTIC,
        candidates=[cand1, cand2],
        active_ids={"c2"},
        best_id="c2",
    )

    # Verify file content
    assert trace_path.exists()
    lines = trace_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2

    record_c1 = json.loads(lines[0])
    assert record_c1["candidate_id"] == "c1"
    assert record_c1["step"] == 1
    assert record_c1["phase"] == "semantic"
    assert record_c1["mean_reward"] == pytest.approx(0.85)
    assert record_c1["is_active"] is False
    assert record_c1["is_best"] is False

    record_c2 = json.loads(lines[1])
    assert record_c2["candidate_id"] == "c2"
    assert record_c2["parent_id"] == "c1"
    assert record_c2["lineage"] == ["c1"]
    assert record_c2["mutation_directive"] == "Added foreign key join rule"
    assert record_c2["mean_reward"] == pytest.approx(0.95)
    assert record_c2["is_active"] is True
    assert record_c2["is_best"] is True
