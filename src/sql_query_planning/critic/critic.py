from __future__ import annotations
import json
import logging
from typing import Any, Optional, Union

from sql_query_planning.catalog.models import (
    GroundingContext,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.catalog.serializer import CatalogContextSerializer
from sql_query_planning.critic.exceptions import (
    GradientJSONDecodeError,
    GradientValidationError,
)
from sql_query_planning.critic.models import (
    PhysicalDiagnosticGradient,
    SemanticDiagnosticGradient,
)
from sql_query_planning.critic.parser import DiagnosticGradientParser
from sql_query_planning.critic.prompt import (
    PhysicalCriticPromptFormatter,
    SemanticCriticPromptFormatter,
)
from sql_query_planning.executor.models import BaselineProfile, QueryResult
from sql_query_planning.generator.accuracy import ExecutionAccuracyEvaluator
from sql_query_planning.generator.models import (
    ExecutionAccuracyResult,
    SemanticGenerationResult,
    SemanticPrompt,
)
from sql_query_planning.optimizer.backend import (
    GemmaModelBackend,
    MockGemmaModelBackend,
)
from sql_query_planning.optimizer.models import (
    DifferentialTelemetry,
    HintVerificationStatus,
    PhysicalOptimizationResult,
    PhysicalPrompt,
)

logger = logging.getLogger(__name__)


class CriticLLM:
    """Reasoning agent powered by Gemma 4 E4B that diagnoses execution failures and emits 4-field textual gradients."""

    def __init__(
        self,
        model_backend: Optional[GemmaModelBackend] = None,
        parser: Optional[DiagnosticGradientParser] = None,
    ):
        self.model_backend = model_backend or MockGemmaModelBackend()
        self.parser = parser or DiagnosticGradientParser()
        self.semantic_formatter = SemanticCriticPromptFormatter()
        self.physical_formatter = PhysicalCriticPromptFormatter()

    def _format_schema_context(
        self, schema_context: Union[str, TableSchema, SchemaCatalog]
    ) -> str:
        """Normalizes schema context to a clean textual representation using CatalogContextSerializer."""
        if isinstance(schema_context, SchemaCatalog):
            return CatalogContextSerializer(catalog=schema_context).serialize_schema_section()
        elif isinstance(schema_context, TableSchema):
            temp_catalog = SchemaCatalog(tables={schema_context.name: schema_context})
            return CatalogContextSerializer(catalog=temp_catalog).serialize_schema_section()
        return str(schema_context)

    def _format_semantic_diff(
        self,
        execution_error: Optional[str] = None,
        candidate_result: Optional[QueryResult] = None,
        gold_result: Optional[QueryResult] = None,
        accuracy_result: Optional[ExecutionAccuracyResult] = None,
    ) -> str:
        """Formats execution failure telemetry into diagnostic text for the prompt."""
        if execution_error:
            return f"Compilation / Execution Error:\n{execution_error.strip()}"

        if candidate_result and candidate_result.error:
            return f"Runtime Execution Error:\n{candidate_result.error.strip()}"

        if accuracy_result is None and candidate_result is not None and gold_result is not None:
            accuracy_result = ExecutionAccuracyEvaluator().evaluate(candidate_result, gold_result)

        if accuracy_result:
            parts = [
                f"Accuracy Match: False",
                f"Candidate Row Count: {accuracy_result.candidate_row_count}",
                f"Gold Row Count: {accuracy_result.gold_row_count}",
            ]
            if accuracy_result.reason:
                parts.append(f"Reason: {accuracy_result.reason}")
            if accuracy_result.multiset_differences:
                parts.append(f"Multiset Differences: {json.dumps(accuracy_result.multiset_differences)}")
            return "\n".join(parts)

        return "Query failed execution or returned tabular result set mismatch against gold benchmark."

    def diagnose_semantic(
        self,
        question: str,
        schema_context: Union[str, TableSchema, SchemaCatalog],
        failed_sql: str,
        target_prompt: Union[SemanticPrompt, str],
        candidate_result: Optional[QueryResult] = None,
        gold_result: Optional[QueryResult] = None,
        execution_error: Optional[str] = None,
        accuracy_result: Optional[ExecutionAccuracyResult] = None,
        temperature: float = 0.0,
    ) -> SemanticDiagnosticGradient:
        """Phase 1 Critic reasoning workflow: diagnoses compilation error or tabular result diff."""
        formatted_schema = self._format_schema_context(schema_context)
        error_or_diff = self._format_semantic_diff(
            execution_error=execution_error,
            candidate_result=candidate_result,
            gold_result=gold_result,
            accuracy_result=accuracy_result,
        )

        prompt = self.semantic_formatter.format_prompt(
            question=question,
            schema_context=formatted_schema,
            failed_sql=failed_sql,
            error_or_diff=error_or_diff,
            target_prompt=target_prompt,
        )

        logger.info("Generating SemanticDiagnosticGradient from Critic LLM...")
        raw_response = self.model_backend.generate(prompt=prompt, temperature=temperature)
        return self.parser.parse_semantic(raw_response)

    def diagnose_semantic_result(
        self,
        result: SemanticGenerationResult,
        target_prompt: Union[SemanticPrompt, str],
        question: str,
        schema_context: Union[str, TableSchema, SchemaCatalog],
        temperature: float = 0.0,
    ) -> SemanticDiagnosticGradient:
        """Convenience method to diagnose a SemanticGenerationResult directly."""
        return self.diagnose_semantic(
            question=question,
            schema_context=schema_context,
            failed_sql=result.generated_sql,
            target_prompt=target_prompt,
            candidate_result=result.execution_result,
            gold_result=result.gold_result,
            execution_error=result.execution_error,
            accuracy_result=result.accuracy_details,
            temperature=temperature,
        )

    def _format_physical_telemetry(
        self,
        timeout_triggered: bool,
        latency_delta_ms: Optional[float],
        speedup_ratio: Optional[float],
        differential_telemetry: Optional[DifferentialTelemetry],
    ) -> str:
        if timeout_triggered:
            delta_str = f" (+{latency_delta_ms:.1f}ms)" if latency_delta_ms is not None else ""
            return (
                f"Adaptive Timeout Guard TRIGGERED: Query execution exceeded timeout cutoff (1.2x T_default){delta_str}. "
                "Execution terminated early and automatically reverted to unhinted DBMS baseline plan."
            )

        if differential_telemetry:
            speedup_str = (
                f"{differential_telemetry.speedup_ratio:.2f}x"
                if differential_telemetry.speedup_ratio is not None
                else "N/A"
            )
            return (
                f"Baseline Runtime: {differential_telemetry.baseline_time_ms:.2f} ms\n"
                f"Hinted Runtime: {differential_telemetry.hinted_time_ms:.2f} ms\n"
                f"Runtime Delta: {differential_telemetry.runtime_delta_ms:+.2f} ms\n"
                f"Speedup Ratio: {speedup_str}"
            )

        parts = []
        if latency_delta_ms is not None:
            parts.append(f"Runtime Delta: {latency_delta_ms:+.2f} ms")
        if speedup_ratio is not None:
            parts.append(f"Speedup Ratio: {speedup_ratio:.2f}x")
        return "\n".join(parts) if parts else "Latency telemetry unavailable."

    def _format_buffer_telemetry(
        self,
        buffer_stats: Optional[Union[dict[str, Any], DifferentialTelemetry]],
        differential_telemetry: Optional[DifferentialTelemetry],
    ) -> str:
        telemetry = differential_telemetry or (buffer_stats if isinstance(buffer_stats, DifferentialTelemetry) else None)
        if telemetry:
            return (
                f"Shared Read Blocks (Disk I/O): Baseline={telemetry.baseline_shared_read_blocks}, "
                f"Hinted={telemetry.hinted_shared_read_blocks} (Delta={telemetry.shared_read_reduction})\n"
                f"Shared Hit Blocks (Cache): Baseline={telemetry.baseline_shared_hit_blocks}, "
                f"Hinted={telemetry.hinted_shared_hit_blocks} (Delta={telemetry.shared_hit_reduction})"
            )

        if isinstance(buffer_stats, dict):
            return json.dumps(buffer_stats, indent=2)

        return "Buffer telemetry not recorded."

    def _format_verification_status(
        self,
        verification_status: Optional[Union[bool, HintVerificationStatus, str]],
        diagnostic_error: Optional[str] = None,
    ) -> str:
        if diagnostic_error:
            return f"Validation / Execution Diagnostic Error: {diagnostic_error}"

        if isinstance(verification_status, HintVerificationStatus):
            if verification_status.hint_ignored:
                ignored_str = ", ".join(h.raw_text for h in verification_status.ignored_hints)
                diag_str = "; ".join(verification_status.diagnostics)
                return (
                    f"UNVERIFIED (HINT IGNORED): DBMS planner silently ignored hints: [{ignored_str}]. "
                    f"Diagnostics: {diag_str}"
                )
            if verification_status.is_verified:
                applied_str = ", ".join(h.raw_text for h in verification_status.applied_hints)
                return f"VERIFIED: All requested hints applied by DBMS planner: [{applied_str}]."
            return f"UNVERIFIED: {'; '.join(verification_status.diagnostics)}"

        if isinstance(verification_status, bool):
            return "VERIFIED" if verification_status else "UNVERIFIED"

        if isinstance(verification_status, str):
            return verification_status

        return "Verification status not provided."

    def diagnose_physical(
        self,
        sql: str,
        grounding_context: Union[str, GroundingContext],
        baseline_plan: Union[str, dict[str, Any], BaselineProfile],
        target_prompt: Union[PhysicalPrompt, str],
        actual_plan: Optional[Union[str, dict[str, Any]]] = None,
        latency_delta_ms: Optional[float] = None,
        buffer_stats: Optional[Union[dict[str, Any], DifferentialTelemetry]] = None,
        verification_status: Optional[Union[bool, HintVerificationStatus, str]] = None,
        timeout_triggered: bool = False,
        speedup_ratio: Optional[float] = None,
        diagnostic_error: Optional[str] = None,
        differential_telemetry: Optional[DifferentialTelemetry] = None,
        temperature: float = 0.0,
    ) -> PhysicalDiagnosticGradient:
        """Phase 2 Critic reasoning workflow: diagnoses timeout cutoffs, latency slowdowns, buffer spikes, or ignored hints."""
        # Normalize grounding context
        grounding_str = (
            grounding_context.full_prompt_context
            if isinstance(grounding_context, GroundingContext)
            else str(grounding_context)
        )

        # Normalize baseline plan
        if isinstance(baseline_plan, BaselineProfile):
            base_plan_str = f"Execution Time: {baseline_plan.execution_time_ms} ms\nPlan: {json.dumps(baseline_plan.telemetry.plan_json)}"
        elif isinstance(baseline_plan, dict):
            base_plan_str = json.dumps(baseline_plan, indent=2)
        else:
            base_plan_str = str(baseline_plan)

        # Normalize actual plan
        if isinstance(actual_plan, dict):
            act_plan_str = json.dumps(actual_plan, indent=2)
        elif actual_plan is not None:
            act_plan_str = str(actual_plan)
        else:
            act_plan_str = "Actual plan not generated (fallback to baseline plan triggered)."

        latency_info = self._format_physical_telemetry(
            timeout_triggered=timeout_triggered,
            latency_delta_ms=latency_delta_ms,
            speedup_ratio=speedup_ratio,
            differential_telemetry=differential_telemetry,
        )

        buffer_info = self._format_buffer_telemetry(
            buffer_stats=buffer_stats,
            differential_telemetry=differential_telemetry,
        )

        verif_str = self._format_verification_status(
            verification_status=verification_status,
            diagnostic_error=diagnostic_error,
        )

        prompt = self.physical_formatter.format_prompt(
            sql=sql,
            grounding_context=grounding_str,
            baseline_plan=base_plan_str,
            actual_plan=act_plan_str,
            latency_info=latency_info,
            buffer_info=buffer_info,
            verification_status=verif_str,
            target_prompt=target_prompt,
        )

        logger.info("Generating PhysicalDiagnosticGradient from Critic LLM...")
        raw_response = self.model_backend.generate(prompt=prompt, temperature=temperature)
        return self.parser.parse_physical(raw_response)

    def diagnose_physical_result(
        self,
        result: PhysicalOptimizationResult,
        target_prompt: Union[PhysicalPrompt, str],
        grounding_context: Union[str, GroundingContext],
        baseline_plan_summary: Optional[str] = None,
        temperature: float = 0.0,
    ) -> PhysicalDiagnosticGradient:
        """Convenience method to diagnose a PhysicalOptimizationResult directly."""
        exec_telemetry = result.execution_result.telemetry if result.execution_result else None
        timeout_triggered = exec_telemetry.fallback_triggered if exec_telemetry else False
        latency_delta = (
            result.differential_telemetry.runtime_delta_ms
            if result.differential_telemetry
            else None
        )
        actual_plan = exec_telemetry.plan_json if exec_telemetry else None
        return self.diagnose_physical(
            sql=result.sql,
            grounding_context=grounding_context,
            baseline_plan=result.baseline_profile or baseline_plan_summary or "Baseline unhinted plan",
            actual_plan=actual_plan,
            target_prompt=target_prompt,
            latency_delta_ms=latency_delta,
            buffer_stats=result.differential_telemetry,
            verification_status=result.verification_status,
            timeout_triggered=timeout_triggered,
            speedup_ratio=result.speedup_ratio,
            diagnostic_error=result.diagnostic_error,
            differential_telemetry=result.differential_telemetry,
            temperature=temperature,
        )
