import pytest
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.optimizer.models import PhysicalPrompt, PhysicalPromptExemplar
from sql_query_planning.pipeline.exceptions import (
    InvalidStateTransitionError,
    PipelineNotReadyError,
    PromptFreezingError,
)
from sql_query_planning.pipeline.models import PipelineState
from sql_query_planning.pipeline.state_machine import PipelineStateMachine
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate


def test_initial_state_is_uninitialized():
    sm = PipelineStateMachine()
    assert sm.state == PipelineState.UNINITIALIZED
    assert sm.frozen_semantic_prompt is None
    assert sm.frozen_physical_prompt is None
    assert not sm.is_ready_for_inference()


def test_valid_sequential_transitions():
    sm = PipelineStateMachine()

    # UNINITIALIZED -> PHASE1_SEMANTIC_TRAINING
    sm.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    assert sm.state == PipelineState.PHASE1_SEMANTIC_TRAINING

    # PHASE1_SEMANTIC_TRAINING -> PHASE1_COMPLETED_FROZEN (via freeze_semantic_prompt)
    candidate = PromptCandidate(
        operational_directives="Rules for semantic SQL generation.",
        exemplar_bank=[PromptExemplar(question="Q1", sql="SELECT 1;")],
        phase=OptimizationPhase.SEMANTIC,
    )
    frozen_p_sql = sm.freeze_semantic_prompt(candidate)
    assert sm.state == PipelineState.PHASE1_COMPLETED_FROZEN
    assert sm.frozen_semantic_prompt is not None
    assert sm.frozen_semantic_prompt.is_frozen
    assert frozen_p_sql.is_frozen

    # PHASE1_COMPLETED_FROZEN -> PHASE2_PHYSICAL_TRAINING
    sm.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)
    assert sm.state == PipelineState.PHASE2_PHYSICAL_TRAINING

    # PHASE2_PHYSICAL_TRAINING -> PHASE2_COMPLETED_FROZEN (via freeze_physical_prompt)
    phys_cand = PromptCandidate(
        operational_directives="Rules for pg_hint_plan.",
        exemplar_bank=[PhysicalPromptExemplar(sql="SELECT 1;", hints="/*+ SeqScan(t) */")],
        phase=OptimizationPhase.PHYSICAL,
    )
    frozen_p_qo = sm.freeze_physical_prompt(phys_cand)
    assert sm.state == PipelineState.PHASE2_COMPLETED_FROZEN
    assert sm.frozen_physical_prompt is not None
    assert sm.frozen_physical_prompt.is_frozen
    assert frozen_p_qo.is_frozen

    # PHASE2_COMPLETED_FROZEN -> READY_FOR_INFERENCE
    sm.transition_to(PipelineState.READY_FOR_INFERENCE)
    assert sm.state == PipelineState.READY_FOR_INFERENCE
    assert sm.is_ready_for_inference()


def test_invalid_transitions_raise_error():
    sm = PipelineStateMachine()

    # Cannot skip directly from UNINITIALIZED to PHASE2_PHYSICAL_TRAINING
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)

    # Cannot skip directly to READY_FOR_INFERENCE from UNINITIALIZED
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(PipelineState.READY_FOR_INFERENCE)

    # In Phase 1 training, cannot jump to Phase 2 training without freezing Phase 1
    sm.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(PipelineState.PHASE2_PHYSICAL_TRAINING)

    # In Phase 1 training, cannot jump to READY_FOR_INFERENCE
    with pytest.raises(InvalidStateTransitionError):
        sm.transition_to(PipelineState.READY_FOR_INFERENCE)


def test_freeze_semantic_prompt_immutability():
    sm = PipelineStateMachine()
    sm.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)

    candidate = PromptCandidate(
        operational_directives="Initial directives.",
        phase=OptimizationPhase.SEMANTIC,
    )
    frozen = sm.freeze_semantic_prompt(candidate)
    assert frozen.is_frozen

    # Cannot record reward on a frozen candidate
    with pytest.raises(PromptFreezingError):
        frozen.record_reward(1.0)

    # Cannot freeze a second semantic prompt without resetting
    candidate2 = PromptCandidate(
        operational_directives="Second directives.",
        phase=OptimizationPhase.SEMANTIC,
    )
    with pytest.raises(PromptFreezingError):
        sm.freeze_semantic_prompt(candidate2)


def test_freeze_physical_prompt_requires_semantic_frozen():
    sm = PipelineStateMachine()
    phys_cand = PromptCandidate(
        operational_directives="Rules for pg_hint_plan.",
        phase=OptimizationPhase.PHYSICAL,
    )

    # Cannot freeze physical prompt while semantic prompt is not yet frozen
    with pytest.raises(PromptFreezingError):
        sm.freeze_physical_prompt(phys_cand)


def test_skip_physical_phase_transition_to_inference():
    sm = PipelineStateMachine()
    candidate = PromptCandidate(
        operational_directives="Directives",
        phase=OptimizationPhase.SEMANTIC,
    )
    sm.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    sm.freeze_semantic_prompt(candidate)
    assert sm.state == PipelineState.PHASE1_COMPLETED_FROZEN

    # Allowed to transition directly to READY_FOR_INFERENCE if physical phase is skipped
    sm.transition_to(PipelineState.READY_FOR_INFERENCE)
    assert sm.is_ready_for_inference()


def test_error_and_reset_transitions():
    sm = PipelineStateMachine()
    sm.transition_to(PipelineState.PHASE1_SEMANTIC_TRAINING)
    sm.transition_to(PipelineState.ERROR)
    assert sm.state == PipelineState.ERROR

    # From ERROR, reset to UNINITIALIZED
    sm.transition_to(PipelineState.UNINITIALIZED)
    assert sm.state == PipelineState.UNINITIALIZED
