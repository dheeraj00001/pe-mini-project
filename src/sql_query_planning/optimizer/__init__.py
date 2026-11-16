"""Physical Plan Optimizer, pg_hint_plan validator, plan verifier, and differential telemetry."""

from sql_query_planning.optimizer.backend import (
    GemmaModelBackend,
    LocalGemmaModelBackend,
    MockGemmaModelBackend,
)
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    HintValidationResult,
    HintVerificationStatus,
    ParsedHint,
    PhysicalOptimizationResult,
    PhysicalPrompt,
    PhysicalPromptExemplar,
)
from sql_query_planning.optimizer.physical_optimizer import PhysicalPlanOptimizer
from sql_query_planning.optimizer.prompt import create_default_physical_prompt
from sql_query_planning.optimizer.telemetry import DifferentialTelemetryCalculator
from sql_query_planning.optimizer.validator import PreExecutionHintValidator
from sql_query_planning.optimizer.verifier import PostExecutionPlanVerifier

__all__ = [
    "DifferentialTelemetry",
    "DifferentialTelemetryCalculator",
    "GemmaModelBackend",
    "HintValidationResult",
    "HintVerificationStatus",
    "LocalGemmaModelBackend",
    "MockGemmaModelBackend",
    "ParsedHint",
    "PhysicalOptimizationResult",
    "PhysicalPlanOptimizer",
    "PhysicalPrompt",
    "PhysicalPromptExemplar",
    "PostExecutionPlanVerifier",
    "PreExecutionHintValidator",
    "create_default_physical_prompt",
]
