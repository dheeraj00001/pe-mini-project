"""ProTeGi natural language gradient descent prompt optimizer with bandit beam search."""

from sql_query_planning.protegi.bandit import (
    DEFAULT_EXPLORATION_COEFFICIENT,
    calculate_ucb_score,
    prune_candidates,
    rank_candidates_by_ucb,
)
from sql_query_planning.protegi.beam_pool import BeamPool
from sql_query_planning.protegi.lineage import LineageTracer
from sql_query_planning.protegi.models import (
    OptimizationPhase,
    PromptCandidate,
)
from sql_query_planning.protegi.mutation import (
    MutationPromptFormatter,
    MutationResponseParser,
    PromptMutationEngine,
)
from sql_query_planning.protegi.optimizer import (
    OptimizationStepResult,
    ProTeGiOptimizer,
)
from sql_query_planning.protegi.rewards import (
    DEFAULT_MAX_SPEEDUP,
    compute_physical_evaluation_reward,
    compute_physical_reward,
    compute_semantic_accuracy_reward,
    compute_semantic_reward,
)

__all__ = [
    "BeamPool",
    "DEFAULT_EXPLORATION_COEFFICIENT",
    "DEFAULT_MAX_SPEEDUP",
    "LineageTracer",
    "MutationPromptFormatter",
    "MutationResponseParser",
    "OptimizationPhase",
    "OptimizationStepResult",
    "ProTeGiOptimizer",
    "PromptCandidate",
    "PromptMutationEngine",
    "calculate_ucb_score",
    "compute_physical_evaluation_reward",
    "compute_physical_reward",
    "compute_semantic_accuracy_reward",
    "compute_semantic_reward",
    "prune_candidates",
    "rank_candidates_by_ucb",
]
