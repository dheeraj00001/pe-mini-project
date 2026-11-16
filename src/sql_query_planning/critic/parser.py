from __future__ import annotations
import json
import re
from typing import Any, Mapping

from pydantic import ValidationError

from sql_query_planning.critic.exceptions import (
    GradientJSONDecodeError,
    GradientValidationError,
)
from sql_query_planning.critic.models import (
    PhysicalDiagnosticGradient,
    SemanticDiagnosticGradient,
)

GENERIC_INSUFFICIENT_PATTERNS = {
    "n/a",
    "none",
    "unknown",
    "null",
    "undefined",
    "error",
    "bug",
    "failed",
    "query failed",
    "something went wrong",
    "bad prompt",
    "fix the prompt",
    "make prompt better",
    "fix it",
    "improve prompt",
    "not good",
    "error in query",
    "something went wrong in execution",
    "prompt is not good enough",
}


class DiagnosticGradientParser:
    """Parses and strictly validates Critic LLM textual gradients."""

    def __init__(self, min_field_length: int = 15):
        self.min_field_length = min_field_length

    def extract_json_payload(self, text: str) -> dict[str, Any]:
        """Extracts JSON dictionary from raw model generation, handling markdown fences or leading/trailing commentary."""
        text_clean = text.strip()

        # Try markdown code fence regex first: ```json ... ``` or ``` ... ```
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text_clean, re.IGNORECASE)
        if fence_match:
            candidate = fence_match.group(1).strip()
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass

        # Try searching for outermost curly braces { ... }
        brace_match = re.search(r"\{[\s\S]*\}", text_clean)
        if brace_match:
            candidate = brace_match.group(0).strip()
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass

        # Try direct parse
        try:
            data = json.loads(text_clean)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

        raise GradientJSONDecodeError(
            f"Failed to extract valid JSON dictionary from Critic LLM response: {text[:200]}..."
        )

    def _verify_substantive_field(self, field_name: str, value: Any) -> str:
        """Ensures field is a non-generic, substantive relational diagnostic text."""
        if not isinstance(value, str):
            raise GradientValidationError(
                f"Field '{field_name}' must be a string, got {type(value).__name__}."
            )

        val = value.strip()
        if len(val) < self.min_field_length:
            raise GradientValidationError(
                f"Field '{field_name}' content is too short ({len(val)} chars < {self.min_field_length} minimum): '{val}'"
            )

        val_lower = val.lower().strip(" .!?:;,'\"")
        if val_lower in GENERIC_INSUFFICIENT_PATTERNS or any(pat == val_lower for pat in GENERIC_INSUFFICIENT_PATTERNS):
            raise GradientValidationError(
                f"Field '{field_name}' contains generic placeholder without substantive diagnostic reasoning: '{val}'"
            )

        return val

    def _validate_gradient_dict(
        self, data: Mapping[str, Any], required_fields: list[str], gradient_type: str
    ) -> dict[str, str]:
        """Generic validator for 4-field diagnostic gradient payloads."""
        # Normalize alias for performance_symptom / failure_symptom if applicable
        dict_data = dict(data)
        if "performance_symptom" in required_fields and "failure_symptom" in dict_data and "performance_symptom" not in dict_data:
            dict_data["performance_symptom"] = dict_data["failure_symptom"]

        for field in required_fields:
            if field not in dict_data:
                raise GradientValidationError(f"Missing required field in {gradient_type} gradient: '{field}'")
            self._verify_substantive_field(field, dict_data[field])

        return {field: str(dict_data[field]).strip() for field in required_fields}

    def validate_semantic_dict(self, data: Mapping[str, Any]) -> dict[str, str]:
        """Validates that a dictionary contains all 4 substantive fields for SemanticDiagnosticGradient."""
        return self._validate_gradient_dict(
            data,
            [
                "failure_symptom",
                "root_cause_analysis",
                "prompt_deficiency",
                "directional_mutation_directive",
            ],
            gradient_type="semantic",
        )

    def validate_physical_dict(self, data: Mapping[str, Any]) -> dict[str, str]:
        """Validates that a dictionary contains all 4 substantive fields for PhysicalDiagnosticGradient."""
        return self._validate_gradient_dict(
            data,
            [
                "performance_symptom",
                "root_cause_analysis",
                "prompt_deficiency",
                "directional_mutation_directive",
            ],
            gradient_type="physical",
        )

    def parse_semantic(self, raw_output: str) -> SemanticDiagnosticGradient:
        """Parses and validates raw LLM output into SemanticDiagnosticGradient."""
        payload = self.extract_json_payload(raw_output)
        clean_data = self.validate_semantic_dict(payload)
        try:
            return SemanticDiagnosticGradient(**clean_data)
        except ValidationError as err:
            raise GradientValidationError(f"Schema validation error for semantic gradient: {err}") from err

    def parse_physical(self, raw_output: str) -> PhysicalDiagnosticGradient:
        """Parses and validates raw LLM output into PhysicalDiagnosticGradient."""
        payload = self.extract_json_payload(raw_output)
        clean_data = self.validate_physical_dict(payload)
        try:
            return PhysicalDiagnosticGradient(**clean_data)
        except ValidationError as err:
            raise GradientValidationError(f"Schema validation error for physical gradient: {err}") from err
