from __future__ import annotations
import logging
import math
from typing import Any, Callable, Optional, Sequence

from sql_query_planning.protegi.bandit import (
    DEFAULT_EXPLORATION_COEFFICIENT,
    prune_candidates,
)
from sql_query_planning.protegi.models import PromptCandidate
from sql_query_planning.protegi.mutation import PromptMutationEngine

logger = logging.getLogger(__name__)


class BeamPool:
    """Manages prompt candidates using beam search of width B=4 and expansion factor k=3."""

    def __init__(
        self,
        beam_width: int = 4,
        expansion_factor: int = 3,
        exploration_coefficient: float = DEFAULT_EXPLORATION_COEFFICIENT,
    ):
        self.beam_width = beam_width
        self.expansion_factor = expansion_factor
        self.exploration_coefficient = exploration_coefficient
        self.candidates: list[PromptCandidate] = []
        self.pruned_history: list[PromptCandidate] = []
        self.generation: int = 0
        self.total_evaluations: int = 0

    def initialize_pool(self, seed_candidates: Sequence[PromptCandidate]) -> None:
        """Initializes the beam pool with seed prompt candidates."""
        self.candidates = list(seed_candidates)[: self.beam_width]
        self.generation = 0
        self.total_evaluations = sum(c.eval_count for c in self.candidates)

    def expand(
        self,
        mutation_engine: PromptMutationEngine,
        gradients_map: Optional[dict[str, list[Any]]] = None,
        default_gradients: Optional[list[Any]] = None,
    ) -> list[PromptCandidate]:
        """Expands each active candidate in the pool by factor k=3 using diagnostic gradients."""
        expanded_candidates: list[PromptCandidate] = []
        for cand in self.candidates:
            gradients = (
                (gradients_map.get(cand.id) if gradients_map else None)
                or default_gradients
                or []
            )
            mutated_variants = mutation_engine.mutate(
                parent_candidate=cand,
                diagnostic_gradients=gradients,
                k=self.expansion_factor,
            )
            expanded_candidates.extend(mutated_variants)

        return expanded_candidates

    def evaluate_and_prune(
        self,
        candidates: Sequence[PromptCandidate],
        eval_fn: Callable[[PromptCandidate], float],
        retain_pool: bool = False,
    ) -> tuple[list[PromptCandidate], list[PromptCandidate]]:
        """Evaluates candidates across mini-batch, updates UCB scores, and prunes to beam width."""
        cand_list = list(candidates)
        if retain_pool:
            existing_ids = {c.id for c in cand_list}
            for parent in self.candidates:
                if parent.id not in existing_ids:
                    cand_list.append(parent)

        for cand in cand_list:
            reward = eval_fn(cand)
            cand.record_reward(reward)
            self.total_evaluations += 1

        active_beam, pruned = prune_candidates(
            cand_list,
            beam_width=self.beam_width,
            total_n=self.total_evaluations,
            c=self.exploration_coefficient,
        )

        self.candidates = active_beam
        self.pruned_history.extend(pruned)
        self.generation += 1

        return active_beam, pruned

    def get_best_candidate(self) -> PromptCandidate:
        """Returns the highest performing candidate in the active beam pool."""
        if not self.candidates:
            raise ValueError("Beam pool is empty.")
        return max(
            self.candidates,
            key=lambda c: (c.mean_reward, c.ucb_score if c.ucb_score is not None else 0.0, c.id),
        )
