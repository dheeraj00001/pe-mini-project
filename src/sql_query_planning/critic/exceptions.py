"""Exceptions for Critic LLM structured textual gradient processing."""


class CriticLLMError(Exception):
    """Base exception for all Critic LLM operations."""
    pass


class GradientJSONDecodeError(CriticLLMError):
    """Raised when Critic LLM response does not contain valid parseable JSON."""
    pass


class GradientValidationError(CriticLLMError):
    """Raised when Critic LLM gradient output fails schema or substantive content validation."""
    pass
