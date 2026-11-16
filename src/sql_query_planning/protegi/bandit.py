from __future__ import annotations
import math
from typing import Optional, Sequence

from sql_query_planning.protegi.models import PromptCandidate

DEFAULT_EXPLORATION_COEFFICIENT: float = math.sqrt(2.0)


def calculate_ucb_score(
    mean_reward: float,
    n_i: int,
    total_n: int,
    c: float = DEFAULT_EXPLORATION_COEFFICIENT,
) -> float:
    """Calculates the Upper Confidence Bound (UCB1) selection score:
    
    UCB_i = \\bar{R}_i + c * \\sqrt{\\frac{\\ln N}{n_i}}
    
    Unevaluated arms (n_i = 0) yield +inf to enforce initial exploration.
    """
    if n_i <= 0:
        return float("inf")

    if total_n <= 1:
        return float(mean_reward)

    exploration_bonus = float(c) * math.sqrt(math.log(float(total_n)) / float(n_i))
    return float(mean_reward) + exploration_bonus


def rank_candidates_by_ucb(
    candidates: Sequence[PromptCandidate],
    total_n: Optional[int] = None,
    c: float = DEFAULT_EXPLORATION_COEFFICIENT,
) -> list[PromptCandidate]:
    """Computes UCB scores for all candidates and sorts them descending."""
    cand_list = list(candidates)
    if not cand_list:
        return []

    n_total = total_n if total_n is not None else sum(cand.eval_count for cand in cand_list)

    for cand in cand_list:
        cand.ucb_score = calculate_ucb_score(
            mean_reward=cand.mean_reward,
            n_i=cand.eval_count,
            total_n=n_total,
            c=c,
        )

    # Sort descending by UCB score; break ties by mean_reward and candidate ID for determinism
    cand_list.sort(
        key=lambda cand: (
            float("-inf") if cand.ucb_score is None else cand.ucb_score,
            cand.mean_reward,
            cand.id,
        ),
        reverse=True,
    )
    return cand_list


def prune_candidates(
    candidates: Sequence[PromptCandidate],
    beam_width: int = 4,
    total_n: Optional[int] = None,
    c: float = DEFAULT_EXPLORATION_COEFFICIENT,
) -> tuple[list[PromptCandidate], list[PromptCandidate]]:
    """Evaluates and prunes prompt candidates using UCB bandit ranking.
    
    Returns:
        tuple[list[PromptCandidate], list[PromptCandidate]]:
            - active_beam: Top B candidates advancing to the next round.
            - pruned: Discarded/culled candidates.
    """
    ranked = rank_candidates_by_ucb(candidates, total_n=total_n, c=c)
    active_beam = ranked[:beam_width]
    pruned = ranked[beam_width:]
    return active_beam, pruned
