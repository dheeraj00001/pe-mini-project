from __future__ import annotations
import copy
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from sql_query_planning.catalog.models import SchemaCatalog
from sql_query_planning.catalog.serializer import CatalogContextSerializer
from sql_query_planning.critic.critic import CriticLLM
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.generator.models import (
    SemanticGenerationResult,
    SemanticPrompt,
)
from sql_query_planning.generator.semantic_generator import SemanticSQLGenerator
from sql_query_planning.optimizer.backend import GemmaModelBackend
from sql_query_planning.optimizer.models import (
    PhysicalOptimizationResult,
    PhysicalPrompt,
)
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer
from sql_query_planning.pipeline.checkpoint import PipelineCheckpointManager
from sql_query_planning.pipeline.exceptions import (
    InvalidStateTransitionError,
    PipelineError,
    PipelineNotReadyError,
    PromptFreezingError,
)
from sql_query_planning.pipeline.models import (
    PipelineCheckpoint,
    PipelineInferenceResult,
    PipelineState,
    PipelineTraceEvent,
    TrainingInstance,
)
from sql_query_planning.pipeline.state_machine import PipelineStateMachine
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate
from sql_query_planning.protegi.optimizer import ProTeGiOptimizer

logger = logging.getLogger(__name__)


class QueryPlanningPipeline:
    """Two-Phase Sequential Optimization Pipeline Orchestrator."""

    def __init__(
        self,
        semantic_generator: Optional[SemanticSQLGenerator] = None,
        physical_optimizer: Optional[PhysicalPlanOptimizer] = None,
        critic_llm: Optional[CriticLLM] = None,
        protegi_optimizer: Optional[ProTeGiOptimizer] = None,
        executor: Optional[DatabaseExecutor] = None,
        default_catalog: Optional[SchemaCatalog] = None,
        state_machine: Optional[PipelineStateMachine] = None,
        checkpoint_manager: Optional[PipelineCheckpointManager] = None,
        trace_file: Optional[Union[str, Path]] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        max_timeout_ms: float = 30000.0,
        max_speedup: float = 10.0,
    ) -> None:
        self.semantic_generator = semantic_generator or SemanticSQLGenerator(executor=executor)
        self.physical_optimizer = physical_optimizer or PhysicalPlanOptimizer(executor=executor)
        self.critic_llm = critic_llm
        self.protegi_optimizer = protegi_optimizer or ProTeGiOptimizer(critic_llm=critic_llm)
        self.executor = executor
        self.default_catalog = default_catalog
        self.state_machine = state_machine or PipelineStateMachine()
        self.checkpoint_manager = checkpoint_manager or PipelineCheckpointManager()
        self.trace_file = Path(trace_file) if trace_file else None
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.max_timeout_ms = max_timeout_ms
        self.max_speedup = max_speedup

        self.metrics_history: dict[str, list[float]] = {
            "semantic_ex": [],
            "physical_reward": [],
        }
        self.total_training_steps = 0

    @property
    def state(self) -> PipelineState:
        return self.state_machine.state

    @property
    def frozen_semantic_prompt(self) -> Optional[PromptCandidate]:
        return self.state_machine.frozen_semantic_prompt

    @property
    def frozen_physical_prompt(self) -> Optional[PromptCandidate]:
        return self.state_machine.frozen_physical_prompt

    def is_ready_for_inference(self) -> bool:
        return self.state_machine.is_ready_for_inference()

    def _record_trace(self, step: int, phase: str, event_type: str, details: dict[str, Any]) -> None:
        if self.trace_file:
            event = PipelineTraceEvent(
                step=step,
                phase=phase,
                event_type=event_type,
                details=details,
            )
            self.checkpoint_manager.record_event(self.trace_file, event)

    def _save_checkpoint(self, step: int) -> None:
        if self.checkpoint_dir:
            ckpt = PipelineCheckpoint(
                state=self.state,
                step=step,
                frozen_semantic_prompt=self.frozen_semantic_prompt,
                frozen_physical_prompt=self.frozen_physical_prompt,
                active_semantic_beam=self.protegi_optimizer.beam_pool.candidates
                if self.state in (PipelineState.PHASE1_SEMANTIC_TRAINING, PipelineState.PHASE1_COMPLETED_FROZEN)
                else [],
                active_physical_beam=self.protegi_optimizer.beam_pool.candidates
                if self.state in (PipelineState.PHASE2_PHYSICAL_TRAINING, PipelineState.PHASE2_COMPLETED_FROZEN)
                else [],
                metrics_history=self.metrics_history,
                metadata={"total_steps": step},
            )
            ckpt_path = self.checkpoint_dir / f"checkpoint_step_{step:04d}.json"
            self.checkpoint_manager.save_checkpoint(ckpt, ckpt_path)

    def train_semantic_phase(
        self,
        batches: Sequence[Sequence[TrainingInstance]],
        initial_prompt: Optional[Union[PromptCandidate, SemanticPrompt]] = None,
        max_steps: Optional[int] = None,
        convergence_threshold: Optional[float] = None,
        schema_catalog: Optional[SchemaCatalog] = None,
        evaluate_batch_fn: Optional[
            Callable[[PromptCandidate, Sequence[TrainingInstance]], Sequence[Any]]
        ] = None,
        auto_freeze: bool = True,
    ) -> PromptCandidate:
        """Executes Phase 1 Semantic Training: optimizes P_SQL candidate pool on training batches to maximize EX."""
        self.state_machine.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)

        # Resolve initial seed candidate
        seed_prompt: Union[PromptCandidate, SemanticPrompt]
        if initial_prompt is not None:
            seed_prompt = initial_prompt
        elif self.semantic_generator.default_prompt is not None:
            seed_prompt = self.semantic_generator.default_prompt
        else:
            seed_prompt = PromptCandidate(
                operational_directives="Convert natural language questions into valid SQL.",
                phase=OptimizationPhase.SEMANTIC,
            )

        self.protegi_optimizer.initialize(
            initial_prompts=seed_prompt,
            phase=OptimizationPhase.SEMANTIC,
        )

        catalog = schema_catalog or self.default_catalog
        if catalog is None:
            raise PipelineError("No SchemaCatalog provided for semantic training.")

        self._record_trace(
            step=self.total_training_steps,
            phase="semantic",
            event_type="PHASE1_INITIALIZED",
            details={"batch_count": len(batches)},
        )

        # Batch optimization loop
        for batch_idx, batch in enumerate(batches, start=1):
            if max_steps is not None and batch_idx > max_steps:
                break

            self.total_training_steps += 1
            failures_for_critic: list[dict[str, Any]] = []

            def eval_candidate(cand: PromptCandidate, instances: Sequence[Any]) -> Sequence[Any]:
                if evaluate_batch_fn is not None:
                    return evaluate_batch_fn(cand, instances)

                sem_prompt = cand.to_semantic_prompt()
                results: list[SemanticGenerationResult] = []

                for inst in instances:
                    gen_res = self.semantic_generator.generate_and_validate(
                        question=inst.question,
                        catalog=catalog,
                        gold_sql=inst.gold_sql,
                        prompt=sem_prompt,
                    )
                    results.append(gen_res)

                    # Collect failures for textual diagnostic gradient generation
                    if gen_res.execution_accuracy is None or gen_res.execution_accuracy < 1.0:
                        failures_for_critic.append(
                            {
                                "question": inst.question,
                                "schema_context": inst.schema_context or "",
                                "candidate_sql": gen_res.generated_sql,
                                "gold_sql": inst.gold_sql,
                                "failure_signal": gen_res.execution_error
                                or (gen_res.accuracy_details.reason if gen_res.accuracy_details else "Result mismatch"),
                            }
                        )

                return results

            # Run ProTeGi optimization step
            step_result = self.protegi_optimizer.step(
                mini_batch=batch,
                evaluate_fn=eval_candidate,
                phase=OptimizationPhase.SEMANTIC,
                evaluation_failures=failures_for_critic,
            )

            self.metrics_history["semantic_ex"].append(step_result.best_mean_reward)

            self._record_trace(
                step=self.total_training_steps,
                phase="semantic",
                event_type="STEP_COMPLETED",
                details={
                    "step": step_result.step,
                    "best_mean_reward": step_result.best_mean_reward,
                    "diagnostic_gradients_count": step_result.diagnostic_gradients_count,
                    "active_beam_size": len(step_result.active_beam),
                },
            )

            self._save_checkpoint(self.total_training_steps)

            # Check convergence
            if (
                convergence_threshold is not None
                and step_result.best_mean_reward >= convergence_threshold
            ):
                logger.info(
                    "Phase 1 Semantic Training converged at step %d with mean EX %.4f >= threshold %.4f.",
                    step_result.step,
                    step_result.best_mean_reward,
                    convergence_threshold,
                )
                break

        best_cand = self.protegi_optimizer.get_best_candidate()

        if auto_freeze:
            frozen = self.state_machine.freeze_semantic_prompt(best_cand)
            self._record_trace(
                step=self.total_training_steps,
                phase="semantic",
                event_type="PROMPT_FROZEN",
                details={
                    "candidate_id": frozen.id,
                    "mean_reward": frozen.mean_reward,
                },
            )
            self._save_checkpoint(self.total_training_steps)
            return frozen

        return best_cand

    def train_physical_phase(
        self,
        batches: Sequence[Sequence[TrainingInstance]],
        initial_prompt: Optional[Union[PromptCandidate, PhysicalPrompt]] = None,
        max_steps: Optional[int] = None,
        convergence_threshold: Optional[float] = None,
        schema_catalog: Optional[SchemaCatalog] = None,
        evaluate_batch_fn: Optional[
            Callable[[PromptCandidate, Sequence[TrainingInstance]], Sequence[Any]]
        ] = None,
        auto_freeze: bool = True,
    ) -> PromptCandidate:
        """Executes Phase 2 Physical Training: optimizes P_QO candidate pool on training batches to maximize VES and speedup."""
        if self.frozen_semantic_prompt is None:
            raise PromptFreezingError(
                "Cannot start Phase 2 Physical Training before Phase 1 Semantic Prompt is locked and frozen."
            )

        self.state_machine.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)

        # Resolve initial seed physical prompt
        seed_prompt: Union[PromptCandidate, PhysicalPrompt]
        if initial_prompt is not None:
            seed_prompt = initial_prompt
        elif self.physical_optimizer.default_prompt is not None:
            seed_prompt = self.physical_optimizer.default_prompt
        else:
            seed_prompt = PromptCandidate(
                operational_directives="Synthesize pg_hint_plan comments to accelerate SQL execution.",
                phase=OptimizationPhase.PHYSICAL,
            )

        self.protegi_optimizer.initialize(
            initial_prompts=seed_prompt,
            phase=OptimizationPhase.PHYSICAL,
        )

        catalog = schema_catalog or self.default_catalog
        if catalog is None:
            raise PipelineError("No SchemaCatalog provided for physical training.")

        self._record_trace(
            step=self.total_training_steps,
            phase="physical",
            event_type="PHASE2_INITIALIZED",
            details={"batch_count": len(batches)},
        )

        # Freeze invariant: Semantic prompt is strictly immutable
        frozen_semantic_prompt_obj = self.frozen_semantic_prompt.to_semantic_prompt()

        for batch_idx, batch in enumerate(batches, start=1):
            if max_steps is not None and batch_idx > max_steps:
                break

            self.total_training_steps += 1
            failures_for_critic: list[dict[str, Any]] = []

            def eval_candidate(cand: PromptCandidate, instances: Sequence[Any]) -> Sequence[Any]:
                if evaluate_batch_fn is not None:
                    return evaluate_batch_fn(cand, instances)

                phys_prompt = cand.to_physical_prompt()
                results: list[PhysicalOptimizationResult] = []

                for inst in instances:
                    # Stage 1: Generate valid SQL using the immutable frozen P_SQL*
                    gen_res = self.semantic_generator.generate(
                        question=inst.question,
                        catalog=catalog,
                        prompt=frozen_semantic_prompt_obj,
                    )
                    sql_query = gen_res.generated_sql
                    if not gen_res.is_valid_syntax and inst.gold_sql:
                        sql_query = inst.gold_sql

                    # Stage 2: Optimize physical execution plan hints
                    phys_res = self.physical_optimizer.optimize(
                        sql=sql_query,
                        catalog=catalog,
                        target_prompt=phys_prompt,
                    )
                    results.append(phys_res)

                    # Gather regressions / unverified / timeouts for Critic LLM diagnosis
                    exec_telemetry = (
                        phys_res.execution_result.telemetry
                        if phys_res.execution_result
                        else None
                    )
                    timeout_flag = (
                        exec_telemetry.fallback_triggered if exec_telemetry else False
                    )

                    if (
                        not phys_res.is_verified
                        or phys_res.speedup_ratio is None
                        or phys_res.speedup_ratio <= 1.0
                        or timeout_flag
                    ):
                        failures_for_critic.append(
                            {
                                "sql": phys_res.sql,
                                "grounding_context": inst.schema_context or "",
                                "baseline_plan": phys_res.baseline_profile or "Baseline unhinted plan",
                                "actual_plan": exec_telemetry.plan_json if exec_telemetry else None,
                                "latency_delta_ms": (
                                    phys_res.differential_telemetry.runtime_delta_ms
                                    if phys_res.differential_telemetry
                                    else None
                                ),
                                "verification_status": phys_res.verification_status,
                                "timeout_triggered": timeout_flag,
                            }
                        )

                return results

            # Run ProTeGi optimization step
            step_result = self.protegi_optimizer.step(
                mini_batch=batch,
                evaluate_fn=eval_candidate,
                phase=OptimizationPhase.PHYSICAL,
                evaluation_failures=failures_for_critic,
            )

            self.metrics_history["physical_reward"].append(step_result.best_mean_reward)

            self._record_trace(
                step=self.total_training_steps,
                phase="physical",
                event_type="STEP_COMPLETED",
                details={
                    "step": step_result.step,
                    "best_mean_reward": step_result.best_mean_reward,
                    "diagnostic_gradients_count": step_result.diagnostic_gradients_count,
                    "active_beam_size": len(step_result.active_beam),
                },
            )

            self._save_checkpoint(self.total_training_steps)

            # Check convergence
            if (
                convergence_threshold is not None
                and step_result.best_mean_reward >= convergence_threshold
            ):
                logger.info(
                    "Phase 2 Physical Training converged at step %d with mean reward %.4f >= threshold %.4f.",
                    step_result.step,
                    step_result.best_mean_reward,
                    convergence_threshold,
                )
                break

        best_cand = self.protegi_optimizer.get_best_candidate()

        if auto_freeze:
            frozen = self.state_machine.freeze_physical_prompt(best_cand)
            self.state_machine.transition_to(PipelineState.READY_FOR_INFERENCE)
            self._record_trace(
                step=self.total_training_steps,
                phase="physical",
                event_type="PROMPT_FROZEN",
                details={
                    "candidate_id": frozen.id,
                    "mean_reward": frozen.mean_reward,
                },
            )
            self._save_checkpoint(self.total_training_steps)
            return frozen

        return best_cand

    def infer(
        self,
        question: str,
        catalog: Optional[SchemaCatalog] = None,
        executor: Optional[DatabaseExecutor] = None,
        use_hints: bool = True,
    ) -> PipelineInferenceResult:
        """Unified inference interface: executes Stage 1 (P_SQL*) and Stage 2 (P_QO*), returning tabular data and telemetry."""
        if not self.is_ready_for_inference() or self.frozen_semantic_prompt is None:
            raise PipelineNotReadyError(
                "Inference requires a frozen semantic prompt (P_SQL*). Complete Phase 1 training or load a checkpoint first."
            )

        active_catalog = catalog or self.default_catalog
        if active_catalog is None:
            raise PipelineError("No SchemaCatalog provided for inference.")

        active_executor = executor or self.executor

        # Stage 1: Constrained Semantic SQL Generation using frozen P_SQL*
        frozen_semantic_prompt_obj = self.frozen_semantic_prompt.to_semantic_prompt()
        gen_res = self.semantic_generator.generate(
            question=question,
            catalog=active_catalog,
            prompt=frozen_semantic_prompt_obj,
        )

        clean_hint = None
        is_valid_hint = True
        is_verified = False
        validation_result = None
        verification_status = None
        diff_telemetry = None
        speedup_ratio = None
        baseline_time_ms = None
        exec_result = None
        fallback_triggered = False

        # Stage 2: Physical Plan Optimization & Hinted Execution
        if use_hints and self.frozen_physical_prompt is not None:
            frozen_phys_prompt_obj = self.frozen_physical_prompt.to_physical_prompt()
            phys_res = self.physical_optimizer.optimize(
                sql=gen_res.generated_sql,
                catalog=active_catalog,
                target_prompt=frozen_phys_prompt_obj,
            )
            clean_hint = phys_res.clean_hint
            is_valid_hint = phys_res.is_valid
            is_verified = phys_res.is_verified
            validation_result = phys_res.validation_result
            verification_status = phys_res.verification_status
            diff_telemetry = phys_res.differential_telemetry
            speedup_ratio = phys_res.speedup_ratio
            if phys_res.baseline_profile:
                baseline_time_ms = phys_res.baseline_profile.execution_time_ms

            exec_result = phys_res.execution_result
            if exec_result and exec_result.telemetry:
                fallback_triggered = exec_result.telemetry.fallback_triggered

        # If hints were not used or physical optimizer had no attached executor, execute unhinted
        if exec_result is None and active_executor is not None:
            try:
                exec_result = active_executor.execute(sql=gen_res.generated_sql)
                if exec_result.telemetry:
                    fallback_triggered = exec_result.telemetry.fallback_triggered
            except Exception as e:
                logger.error("Unhinted execution failed: %s", e)

        # Extract execution details
        columns = exec_result.columns if exec_result else []
        rows = exec_result.rows if exec_result else []
        row_count = len(rows)
        execution_time_ms = (
            exec_result.telemetry.actual_total_time_ms
            if (exec_result and exec_result.telemetry)
            else 0.0
        )
        execution_error = exec_result.error if exec_result else None
        is_executable = (exec_result is not None) and (execution_error is None)

        self._record_trace(
            step=self.total_training_steps,
            phase="inference",
            event_type="INFERENCE_EXECUTED",
            details={
                "question": question,
                "sql": gen_res.generated_sql,
                "hint": clean_hint,
                "fallback_triggered": fallback_triggered,
                "speedup_ratio": speedup_ratio,
            },
        )

        return PipelineInferenceResult(
            question=question,
            generated_sql=gen_res.generated_sql,
            clean_hint=clean_hint,
            is_valid_syntax=gen_res.is_valid_syntax,
            is_valid_hint=is_valid_hint,
            is_verified=is_verified,
            is_executable=is_executable,
            fallback_triggered=fallback_triggered,
            columns=columns,
            rows=rows,
            row_count=row_count,
            execution_time_ms=execution_time_ms,
            baseline_time_ms=baseline_time_ms,
            speedup_ratio=speedup_ratio,
            execution_error=execution_error,
            verification_status=verification_status,
            validation_result=validation_result,
            differential_telemetry=diff_telemetry,
            query_result=exec_result,
        )

    def save_checkpoint(self, checkpoint_path: Union[str, Path]) -> Path:
        """Saves current pipeline state and candidate pools to a checkpoint file."""
        ckpt = PipelineCheckpoint(
            state=self.state,
            step=self.total_training_steps,
            frozen_semantic_prompt=self.frozen_semantic_prompt,
            frozen_physical_prompt=self.frozen_physical_prompt,
            active_semantic_beam=self.protegi_optimizer.beam_pool.candidates
            if self.state in (PipelineState.PHASE1_SEMANTIC_TRAINING, PipelineState.PHASE1_COMPLETED_FROZEN)
            else [],
            active_physical_beam=self.protegi_optimizer.beam_pool.candidates
            if self.state in (PipelineState.PHASE2_PHYSICAL_TRAINING, PipelineState.PHASE2_COMPLETED_FROZEN)
            else [],
            metrics_history=self.metrics_history,
            metadata={"total_steps": self.total_training_steps},
        )
        return self.checkpoint_manager.save_checkpoint(ckpt, checkpoint_path)

    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Restores pipeline state, frozen prompts, and metrics from a checkpoint file."""
        ckpt = self.checkpoint_manager.load_checkpoint(checkpoint_path)
        self.state_machine._state = ckpt.state
        self.state_machine._frozen_semantic_prompt = ckpt.frozen_semantic_prompt
        self.state_machine._frozen_physical_prompt = ckpt.frozen_physical_prompt
        self.metrics_history = ckpt.metrics_history
        self.total_training_steps = ckpt.step
        logger.info(
            "Restored pipeline checkpoint: state=%s, step=%d.",
            ckpt.state.value,
            ckpt.step,
        )
