from __future__ import annotations
import logging
import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union
from pydantic import BaseModel, Field

from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.generator.models import SemanticPrompt
from sql_query_planning.optimizer.backend import GemmaModelBackend
from sql_query_planning.optimizer.models import PhysicalPrompt
from sql_query_planning.protegi.bandit import (
    DEFAULT_EXPLORATION_COEFFICIENT,
    prune_candidates,
)
from sql_query_planning.protegi.beam_pool import BeamPool
from sql_query_planning.protegi.lineage import LineageTracer
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.mutation import PromptMutationEngine
from sql_query_planning.protegi.rewards import (
    DEFAULT_MAX_SPEEDUP,
    compute_physical_reward,
    compute_semantic_reward,
)

logger = logging.getLogger(__name__)


class OptimizationStepResult(BaseModel):
    """Execution telemetry and candidate state resulting from one ProTeGi optimization step."""

    step: int
    phase: OptimizationPhase
    active_beam: list[PromptCandidate]
    pruned_candidates: list[PromptCandidate]
    best_candidate: PromptCandidate
    best_mean_reward: float
    diagnostic_gradients_count: int = 0


class ProTeGiOptimizer:
    """Natural language gradient descent optimizer (ProTeGi) driving UCB bandit beam search."""

    def __init__(
        self,
        critic_llm: Optional[CriticLLM] = None,
        mutation_engine: Optional[PromptMutationEngine] = None,
        model_backend: Optional[GemmaModelBackend] = None,
        beam_width: int = 4,
        expansion_factor: int = 3,
        exploration_coefficient: float = DEFAULT_EXPLORATION_COEFFICIENT,
        max_speedup: float = DEFAULT_MAX_SPEEDUP,
        trace_file: Optional[Union[str, Path]] = None,
    ):
        self.critic_llm = critic_llm
        self.mutation_engine = mutation_engine or PromptMutationEngine(model_backend=model_backend)
        self.beam_width = beam_width
        self.expansion_factor = expansion_factor
        self.exploration_coefficient = exploration_coefficient
        self.max_speedup = max_speedup

        self.beam_pool = BeamPool(
            beam_width=beam_width,
            expansion_factor=expansion_factor,
            exploration_coefficient=exploration_coefficient,
        )
        self.tracer = LineageTracer(trace_file=trace_file)
        self.current_step = 0

    def initialize(
        self,
        initial_prompts: Union[
            PromptCandidate,
            SemanticPrompt,
            PhysicalPrompt,
            Sequence[Union[PromptCandidate, SemanticPrompt, PhysicalPrompt]],
        ],
        phase: OptimizationPhase = OptimizationPhase.SEMANTIC,
    ) -> None:
        """Initializes the beam pool with one or more seed prompt candidates."""
        candidates: list[PromptCandidate] = []
        raw_list = (
            list(initial_prompts)
            if isinstance(initial_prompts, (list, tuple))
            else [initial_prompts]
        )

        for item in raw_list:
            if isinstance(item, PromptCandidate):
                candidates.append(item)
            elif isinstance(item, SemanticPrompt):
                candidates.append(PromptCandidate.from_semantic_prompt(item))
            elif isinstance(item, PhysicalPrompt):
                candidates.append(PromptCandidate.from_physical_prompt(item))
            else:
                raise TypeError(f"Unsupported seed prompt type: {type(item)}")

        for c in candidates:
            c.phase = phase

        self.beam_pool.initialize_pool(candidates)
        self.current_step = 0

    def diagnose_evaluation_failures(
        self,
        failures: Sequence[Any],
        target_prompt: Union[PromptCandidate, SemanticPrompt, PhysicalPrompt],
        phase: OptimizationPhase = OptimizationPhase.SEMANTIC,
    ) -> list[Union[SemanticDiagnosticGradient, PhysicalDiagnosticGradient]]:
        """Uses CriticLLM to generate structured 4-field diagnostic gradients for failures."""
        if self.critic_llm is None or not failures:
            return []

        gradients: list[Union[SemanticDiagnosticGradient, PhysicalDiagnosticGradient]] = []
        target_prompt_obj = (
            target_prompt.to_semantic_prompt()
            if isinstance(target_prompt, PromptCandidate) and phase == OptimizationPhase.SEMANTIC
            else (
                target_prompt.to_physical_prompt()
                if isinstance(target_prompt, PromptCandidate) and phase == OptimizationPhase.PHYSICAL
                else target_prompt
            )
        )

        for fail in failures:
            try:
                if phase == OptimizationPhase.SEMANTIC:
                    if hasattr(fail, "generated_sql"):
                        grad = self.critic_llm.diagnose_semantic_result(
                            fail,
                            target_prompt=target_prompt_obj,  # type: ignore
                        )
                        gradients.append(grad)
                    elif isinstance(fail, dict):
                        grad = self.critic_llm.diagnose_semantic(
                            question=fail.get("question", ""),
                            schema_context=fail.get("schema_context", ""),
                            failed_sql=fail.get("candidate_sql", fail.get("failed_sql", fail.get("sql", ""))),
                            target_prompt=target_prompt_obj,  # type: ignore
                            execution_error=fail.get("failure_signal", fail.get("error", None)),
                        )
                        gradients.append(grad)
                elif phase == OptimizationPhase.PHYSICAL:
                    if hasattr(fail, "hinted_query"):
                        grad = self.critic_llm.diagnose_physical_result(
                            fail,
                            target_prompt=target_prompt_obj,  # type: ignore
                        )
                        gradients.append(grad)
                    elif isinstance(fail, dict):
                        grad = self.critic_llm.diagnose_physical(
                            sql=fail.get("sql", ""),
                            grounding_context=fail.get("grounding_context", ""),
                            baseline_plan=fail.get("baseline_plan", ""),
                            target_prompt=target_prompt_obj,  # type: ignore
                            actual_plan=fail.get("actual_plan", None),
                            latency_delta_ms=fail.get("latency_delta_ms", None),
                            verification_status=fail.get("verification_status", fail.get("is_verified", None)),
                            timeout_triggered=fail.get("timeout_triggered", False),
                        )
                        gradients.append(grad)
            except Exception as err:
                logger.warning("Failed to generate diagnostic gradient for failure: %s", err)

        return gradients

    def step(
        self,
        mini_batch: Sequence[Any],
        evaluate_fn: Callable[[PromptCandidate, Sequence[Any]], Any],
        phase: OptimizationPhase = OptimizationPhase.SEMANTIC,
        retain_parents: bool = True,
        diagnostic_gradients: Optional[Sequence[Any]] = None,
        evaluation_failures: Optional[Sequence[Any]] = None,
    ) -> OptimizationStepResult:
        """Performs one complete ProTeGi optimization iteration:
        
        1. Emits 4-field diagnostic gradients (via Critic LLM or caller input).
        2. Expands active candidates using mutation engine -> k variants per candidate.
        3. Evaluates candidates against the validation mini-batch.
        4. Calculates UCB1 scores and prunes underperforming candidates to beam width B.
        5. Records complete candidate lineages and evaluation trajectories to JSONL traces.
        """
        if not self.beam_pool.candidates:
            raise ValueError("Optimizer beam pool is empty. Call initialize() first.")

        self.current_step += 1

        # 1. Gather diagnostic gradients (using CriticLLM if failure traces are provided)
        aggregated_gradients = list(diagnostic_gradients or [])
        if not aggregated_gradients and evaluation_failures and self.critic_llm is not None:
            active_parent = self.beam_pool.get_best_candidate()
            diagnosed = self.diagnose_evaluation_failures(
                failures=evaluation_failures,
                target_prompt=active_parent,
                phase=phase,
            )
            aggregated_gradients.extend(diagnosed)

        # 2. Expand candidates using mutation engine
        expanded = self.beam_pool.expand(
            mutation_engine=self.mutation_engine,
            default_gradients=aggregated_gradients,
        )

        # 3. Evaluate and prune candidates via BeamPool
        def score_candidate(cand: PromptCandidate) -> float:
            eval_output = evaluate_fn(cand, mini_batch)
            if phase == OptimizationPhase.SEMANTIC:
                return compute_semantic_reward(eval_output)
            return compute_physical_reward(eval_output, max_speedup=self.max_speedup)

        active_beam, pruned = self.beam_pool.evaluate_and_prune(
            candidates=expanded,
            eval_fn=score_candidate,
            retain_pool=retain_parents,
        )

        best_cand = self.beam_pool.get_best_candidate()

        # 4. Record lineage and performance trajectory in trace
        all_evaluated = list(active_beam) + list(pruned)
        self.tracer.record_step(
            step=self.current_step,
            phase=phase,
            candidates=all_evaluated,
            active_ids={c.id for c in active_beam},
            best_id=best_cand.id,
        )

        return OptimizationStepResult(
            step=self.current_step,
            phase=phase,
            active_beam=active_beam,
            pruned_candidates=pruned,
            best_candidate=best_cand,
            best_mean_reward=best_cand.mean_reward,
            diagnostic_gradients_count=len(aggregated_gradients),
        )

    def optimize(
        self,
        batches: Sequence[Sequence[Any]],
        evaluate_fn: Callable[[PromptCandidate, Sequence[Any]], Any],
        phase: OptimizationPhase = OptimizationPhase.SEMANTIC,
        retain_parents: bool = False,
        diagnostic_gradients: Optional[Sequence[Any]] = None,
    ) -> PromptCandidate:
        """Runs iterative ProTeGi prompt optimization across a sequence of mini-batches."""
        for batch in batches:
            self.step(
                mini_batch=batch,
                evaluate_fn=evaluate_fn,
                phase=phase,
                retain_parents=retain_parents,
                diagnostic_gradients=diagnostic_gradients,
            )
        return self.beam_pool.get_best_candidate()

    def get_best_candidate(self) -> PromptCandidate:
        """Returns the highest-scoring candidate in the active beam pool."""
        return self.beam_pool.get_best_candidate()
