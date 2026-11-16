from __future__ import annotations
import copy
import logging
from typing import Optional, Union

from sql_query_planning.generator.models import SemanticPrompt
from sql_query_planning.optimizer.models import PhysicalPrompt
from sql_query_planning.pipeline.exceptions import (
    InvalidStateTransitionError,
    PipelineNotReadyError,
    PromptFreezingError,
)
from sql_query_planning.pipeline.models import PipelineState
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate

logger = logging.getLogger(__name__)


class PipelineStateMachine:
    """State machine enforcing strict staged execution and prompt freezing invariants."""

    _ALLOWED_TRANSITIONS: dict[PipelineState, set[PipelineState]] = {
        PipelineState.UNINITIALIZED: {
            PipelineState.PHASE1_SEMANTIC_TRAINING,
            PipelineState.ERROR,
        },
        PipelineState.PHASE1_SEMANTIC_TRAINING: {
            PipelineState.PHASE1_COMPLETED_FROZEN,
            PipelineState.ERROR,
        },
        PipelineState.PHASE1_COMPLETED_FROZEN: {
            PipelineState.PHASE2_PHYSICAL_TRAINING,
            PipelineState.READY_FOR_INFERENCE,
            PipelineState.ERROR,
        },
        PipelineState.PHASE2_PHYSICAL_TRAINING: {
            PipelineState.PHASE2_COMPLETED_FROZEN,
            PipelineState.ERROR,
        },
        PipelineState.PHASE2_COMPLETED_FROZEN: {
            PipelineState.READY_FOR_INFERENCE,
            PipelineState.ERROR,
        },
        PipelineState.READY_FOR_INFERENCE: {
            PipelineState.UNINITIALIZED,
            PipelineState.PHASE1_SEMANTIC_TRAINING,
            PipelineState.ERROR,
        },
        PipelineState.ERROR: {
            PipelineState.UNINITIALIZED,
        },
    }

    def __init__(self) -> None:
        self._state: PipelineState = PipelineState.UNINITIALIZED
        self._frozen_semantic_prompt: Optional[PromptCandidate] = None
        self._frozen_physical_prompt: Optional[PromptCandidate] = None

    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def frozen_semantic_prompt(self) -> Optional[PromptCandidate]:
        return self._frozen_semantic_prompt

    @property
    def frozen_physical_prompt(self) -> Optional[PromptCandidate]:
        return self._frozen_physical_prompt

    def transition_to(self, target: PipelineState) -> None:
        """Transitions state machine to the target state, validating against allowed transitions."""
        if target == self._state:
            return

        allowed = self._ALLOWED_TRANSITIONS.get(self._state, set())
        if target not in allowed:
            raise InvalidStateTransitionError(
                f"Illegal state transition from {self._state.value} to {target.value}."
            )

        if target == PipelineState.READY_FOR_INFERENCE and self._frozen_semantic_prompt is None:
            raise InvalidStateTransitionError(
                "Cannot transition to READY_FOR_INFERENCE without a locked and frozen semantic prompt."
            )

        logger.info("Transitioning pipeline state: %s -> %s", self._state.value, target.value)
        self._state = target

    def freeze_semantic_prompt(
        self, prompt: Union[PromptCandidate, SemanticPrompt]
    ) -> PromptCandidate:
        """Locks and freezes the optimal Semantic SQL Prompt candidate (P_SQL*), making it immutable."""
        if self._frozen_semantic_prompt is not None:
            raise PromptFreezingError(
                "Semantic prompt P_SQL* is already locked and frozen; cannot overwrite."
            )

        if self._state not in (
            PipelineState.PHASE1_SEMANTIC_TRAINING,
            PipelineState.UNINITIALIZED,
        ):
            raise InvalidStateTransitionError(
                f"Cannot freeze semantic prompt from state {self._state.value}."
            )

        if isinstance(prompt, SemanticPrompt):
            candidate = PromptCandidate.from_semantic_prompt(prompt)
        elif isinstance(prompt, PromptCandidate):
            candidate = copy.deepcopy(prompt)
        else:
            raise TypeError(f"Unsupported prompt type for freezing: {type(prompt)}")

        candidate.phase = OptimizationPhase.SEMANTIC
        candidate.is_frozen = True
        self._frozen_semantic_prompt = candidate

        self.transition_to(PipelineState.PHASE1_COMPLETED_FROZEN)
        logger.info(
            "P_SQL* locked and frozen successfully (id=%s, mean_reward=%.4f).",
            candidate.id,
            candidate.mean_reward,
        )
        return candidate

    def freeze_physical_prompt(
        self, prompt: Union[PromptCandidate, PhysicalPrompt]
    ) -> PromptCandidate:
        """Locks and freezes the optimal Physical Plan Optimizer Prompt candidate (P_QO*), making it immutable."""
        if self._frozen_semantic_prompt is None:
            raise PromptFreezingError(
                "Cannot freeze physical prompt P_QO* before semantic prompt P_SQL* is locked and frozen."
            )

        if self._frozen_physical_prompt is not None:
            raise PromptFreezingError(
                "Physical prompt P_QO* is already locked and frozen; cannot overwrite."
            )

        if self._state not in (
            PipelineState.PHASE2_PHYSICAL_TRAINING,
            PipelineState.PHASE1_COMPLETED_FROZEN,
            PipelineState.UNINITIALIZED,
        ):
            raise InvalidStateTransitionError(
                f"Cannot freeze physical prompt from state {self._state.value}."
            )

        if isinstance(prompt, PhysicalPrompt):
            candidate = PromptCandidate.from_physical_prompt(prompt)
        elif isinstance(prompt, PromptCandidate):
            candidate = copy.deepcopy(prompt)
        else:
            raise TypeError(f"Unsupported prompt type for freezing: {type(prompt)}")

        candidate.phase = OptimizationPhase.PHYSICAL
        candidate.is_frozen = True
        self._frozen_physical_prompt = candidate

        self.transition_to(PipelineState.PHASE2_COMPLETED_FROZEN)
        logger.info(
            "P_QO* locked and frozen successfully (id=%s, mean_reward=%.4f).",
            candidate.id,
            candidate.mean_reward,
        )
        return candidate

    def is_ready_for_inference(self) -> bool:
        """Checks if pipeline state and frozen prompts satisfy inference prerequisites."""
        return (
            self._state == PipelineState.READY_FOR_INFERENCE
            and self._frozen_semantic_prompt is not None
        )
