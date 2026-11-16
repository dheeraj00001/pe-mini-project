import math
import pytest

from sql_query_planning.protegi.bandit import (
    DEFAULT_EXPLORATION_COEFFICIENT,
    calculate_ucb_score,
    prune_candidates,
    rank_candidates_by_ucb,
)
from sql_query_planning.protegi.models import PromptCandidate


def test_calculate_ucb_score_mathematical_precision():
    # Worked example from independent source of truth:
    # R_bar = 0.75, c = sqrt(2), N = 100, n_i = 10
    # ln(100) = 4.605170185988092
    # ln(N) / n_i = 0.4605170185988092
    # sqrt(ln(N) / n_i) = 0.6786140424415392
    # exploration_bonus = sqrt(2) * 0.6786140424415392 = 0.9596906232747065
    # expected_ucb = 0.75 + 0.9596906232747065 = 1.7096906232747065
    c = math.sqrt(2.0)
    score = calculate_ucb_score(mean_reward=0.75, n_i=10, total_n=100, c=c)
    expected = 0.75 + math.sqrt(2.0) * math.sqrt(math.log(100) / 10.0)
    assert score == pytest.approx(expected, rel=1e-9)
    assert score == pytest.approx(1.7097051824376164, rel=1e-9)


def test_calculate_ucb_score_zero_evaluations_infinite():
    # Unevaluated arm has infinite score to guarantee initial exploration
    score = calculate_ucb_score(mean_reward=0.0, n_i=0, total_n=50)
    assert score == float("inf")


def test_calculate_ucb_score_single_total_evaluation():
    # N=1, n_i=1 -> ln(1) = 0 -> bonus = 0 -> UCB = mean_reward
    score = calculate_ucb_score(mean_reward=0.85, n_i=1, total_n=1)
    assert score == pytest.approx(0.85)


def test_calculate_ucb_score_configurable_c():
    c1 = 0.5
    c2 = 2.0
    score_low_c = calculate_ucb_score(mean_reward=0.5, n_i=5, total_n=20, c=c1)
    score_high_c = calculate_ucb_score(mean_reward=0.5, n_i=5, total_n=20, c=c2)
    assert score_high_c > score_low_c


def test_rank_candidates_by_ucb():
    # Candidate 1: well tested, moderate mean
    cand1 = PromptCandidate(id="c1", operational_directives="Directives 1")
    cand1.record_reward(0.8)
    cand1.record_reward(0.8)

    # Candidate 2: tested once, slightly lower mean but high uncertainty
    cand2 = PromptCandidate(id="c2", operational_directives="Directives 2")
    cand2.record_reward(0.7)

    # Candidate 3: unvisited arm (eval_count=0) -> should be first with inf UCB
    cand3 = PromptCandidate(id="c3", operational_directives="Directives 3")

    candidates = [cand1, cand2, cand3]
    # Total N = 2 + 1 + 0 = 3
    ranked = rank_candidates_by_ucb(candidates)

    assert ranked[0].id == "c3"
    assert ranked[0].ucb_score == float("inf")
    # For cand2: mean=0.7, n=1, N=3. ln(3)/1 = 1.0986, sqrt*sqrt(2) = 1.482. UCB ~ 2.18
    # For cand1: mean=0.8, n=2, N=3. ln(3)/2 = 0.5493, sqrt*sqrt(2) = 1.048. UCB ~ 1.84
    assert ranked[1].id == "c2"
    assert ranked[2].id == "c1"
    assert ranked[1].ucb_score > ranked[2].ucb_score


def test_prune_candidates_beam_width():
    candidates = []
    for i in range(10):
        c = PromptCandidate(id=f"c_{i}", operational_directives=f"Directives {i}")
        # Give diverse scores
        for _ in range(5):
            c.record_reward(0.1 * i)
        candidates.append(c)

    active_beam, pruned = prune_candidates(candidates, beam_width=4)

    assert len(active_beam) == 4
    assert len(pruned) == 6

    # Verify that all candidates in active beam have higher or equal UCB scores than all in pruned
    lowest_active_ucb = min(c.ucb_score for c in active_beam)
    highest_pruned_ucb = max(c.ucb_score for c in pruned)
    assert lowest_active_ucb >= highest_pruned_ucb
