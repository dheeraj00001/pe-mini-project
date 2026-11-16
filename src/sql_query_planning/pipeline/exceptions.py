"""Exceptions for the Two-Phase Query Planning Pipeline."""

class PipelineError(Exception):
    """Base exception for all pipeline orchestration errors."""
    pass


class InvalidStateTransitionError(PipelineError):
    """Raised when an illegal state transition is attempted in the pipeline."""
    pass


class PromptFreezingError(PipelineError):
    """Raised when an operation violates prompt freezing invariants or attempts to modify a frozen prompt."""
    pass


class PipelineNotReadyError(PipelineError):
    """Raised when inference or downstream operations are invoked before required pipeline phases are completed."""
    pass
