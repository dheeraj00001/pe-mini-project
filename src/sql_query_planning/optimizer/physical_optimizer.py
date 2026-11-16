"""Physical Plan Optimizer & Hint-Application Verifier coordinating Gemma 4 E4B."""

from __future__ import annotations
import logging
import re
from typing import Optional
from sql_query_planning.catalog.models import SchemaCatalog
from sql_query_planning.catalog.serializer import CatalogContextSerializer
from sql_query_planning.executor.database_executor import DatabaseExecutor
from sql_query_planning.executor.models import (
    BaselineProfile,
    QueryResult,
)
from sql_query_planning.optimizer.backend import (
    GemmaModelBackend,
    MockGemmaModelBackend,
)
from sql_query_planning.optimizer.models import (
    HintVerificationStatus,
    PhysicalOptimizationResult,
    PhysicalPrompt,
)
from sql_query_planning.optimizer.prompt import create_default_physical_prompt
from sql_query_planning.optimizer.telemetry import DifferentialTelemetryCalculator
from sql_query_planning.optimizer.validator import PreExecutionHintValidator
from sql_query_planning.optimizer.verifier import PostExecutionPlanVerifier

logger = logging.getLogger(__name__)


class PhysicalPlanOptimizer:
    """Physical Plan Optimizer using Gemma 4 E4B with pre-execution validation and post-execution verification."""

    def __init__(
        self,
        model_backend: Optional[GemmaModelBackend] = None,
        executor: Optional[DatabaseExecutor] = None,
        validator: Optional[PreExecutionHintValidator] = None,
        verifier: Optional[PostExecutionPlanVerifier] = None,
        telemetry_calculator: Optional[DifferentialTelemetryCalculator] = None,
        context_serializer: Optional[CatalogContextSerializer] = None,
        default_prompt: Optional[PhysicalPrompt] = None,
    ):
        self.model_backend = model_backend or MockGemmaModelBackend()
        self.executor = executor
        self.validator = validator or PreExecutionHintValidator()
        self.verifier = verifier or PostExecutionPlanVerifier()
        self.telemetry_calculator = (
            telemetry_calculator or DifferentialTelemetryCalculator()
        )
        self.context_serializer = context_serializer
        self.default_prompt = default_prompt or create_default_physical_prompt()

    @staticmethod
    def clean_hint(raw_text: str) -> str:
        """Extracts and sanitizes the /*+ ... */ hint block from model output."""
        text = raw_text.strip()

        # Remove markdown code fences if present
        fence_match = re.search(
            r"```(?:sql)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE
        )
        if fence_match:
            text = fence_match.group(1).strip()

        # Look for /*+ ... */
        comment_match = re.search(r"/\*\+\s*(.*?)\s*\*/", text, re.DOTALL)
        if comment_match:
            return f"/*+ {comment_match.group(1).strip()} */"

        # If bare hint directives without comments
        if any(
            hint in text.lower()
            for hint in ("leading(", "hashjoin(", "nestloop(", "indexscan(", "seqscan(")
        ):
            return f"/*+ {text.strip()} */"

        return text

    def optimize(
        self,
        sql: str,
        catalog: Optional[SchemaCatalog] = None,
        baseline_profile: Optional[BaselineProfile] = None,
        target_prompt: Optional[PhysicalPrompt] = None,
        temperature: float = 0.0,
    ) -> PhysicalOptimizationResult:
        """Synthesizes, validates, executes, and verifies physical execution hints for target SQL query."""
        unhinted_sql = sql.strip()

        # 1. Profile baseline execution if not provided
        if baseline_profile is None and self.executor is not None:
            try:
                baseline_profile = self.executor.profile_baseline(unhinted_sql)
            except Exception as baseline_err:
                logger.error("Failed to profile baseline execution: %s", baseline_err)
                return PhysicalOptimizationResult(
                    sql=unhinted_sql,
                    is_valid=False,
                    is_verified=False,
                    diagnostic_error=f"Baseline profiling failed: {baseline_err}",
                )

        # 2. Extract grounding context
        grounding_context_str = ""
        if self.context_serializer is not None:
            grounding_context_str = (
                self.context_serializer.serialize_physical_context(unhinted_sql)
            )
        elif catalog is not None:
            # Fallback serializer if catalog provided
            serializer = CatalogContextSerializer(catalog=catalog)
            schema_sec = serializer.serialize_schema_section()
            idx_sec = serializer.serialize_indexes_section()
            stats_sec = serializer.serialize_statistics_section()
            plan_sec = ""
            if baseline_profile is not None and baseline_profile.telemetry.plan_json:
                try:
                    from sql_query_planning.catalog.plan_parser import ExplainPlanParser
                    b_tree = ExplainPlanParser.parse(baseline_profile.telemetry.plan_json)
                    plan_sec = serializer.serialize_baseline_plan_section(b_tree)
                except Exception as plan_err:
                    logger.debug("Failed to serialize baseline plan from profile: %s", plan_err)
            grounding_context_str = "\n\n".join(
                s for s in (schema_sec, idx_sec, stats_sec, plan_sec) if s
            )

        # 3. Format Target Prompt
        active_prompt = target_prompt or self.default_prompt
        prompt_text = active_prompt.format_prompt(
            sql=unhinted_sql,
            grounding_context=grounding_context_str,
        )

        # 4. Generate Hints using Gemma 4 E4B
        raw_output = self.model_backend.generate(
            prompt=prompt_text,
            temperature=temperature,
        )
        clean_hint_str = self.clean_hint(raw_output)

        # 5. Pre-Execution Validation
        validation_result = self.validator.validate(
            hint_text=clean_hint_str,
            sql=unhinted_sql,
            catalog=catalog,
        )

        # 6. Pre-Execution Rejection: abort if hints are invalid, nonexistent aliases, or unindexed scans
        if not validation_result.is_valid:
            diagnostic_msg = "; ".join(validation_result.diagnostic_errors)
            logger.warning(
                "Pre-execution hint validation failed: %s; rejecting execution",
                diagnostic_msg,
            )
            return PhysicalOptimizationResult(
                sql=unhinted_sql,
                raw_hint_output=raw_output,
                clean_hint=clean_hint_str,
                validation_result=validation_result,
                is_valid=False,
                is_verified=False,
                diagnostic_error=diagnostic_msg,
                speedup_ratio=None,
                baseline_profile=baseline_profile,
            )

        # 7. Execute in Database Sandbox (if executor available)
        if self.executor is None:
            return PhysicalOptimizationResult(
                sql=unhinted_sql,
                raw_hint_output=raw_output,
                clean_hint=clean_hint_str,
                validation_result=validation_result,
                is_valid=True,
                is_verified=False,
                speedup_ratio=None,
                baseline_profile=baseline_profile,
            )

        exec_result: QueryResult = self.executor.execute(
            sql=unhinted_sql,
            hint=clean_hint_str,
            baseline_profile=baseline_profile,
        )

        # 8. Check for execution errors or adaptive timeout fallback
        if exec_result.error:
            return PhysicalOptimizationResult(
                sql=unhinted_sql,
                raw_hint_output=raw_output,
                clean_hint=clean_hint_str,
                validation_result=validation_result,
                is_valid=True,
                execution_result=exec_result,
                is_verified=False,
                speedup_ratio=None,
                diagnostic_error=f"Hinted execution failed: {exec_result.error}",
                baseline_profile=baseline_profile,
            )

        if (
            exec_result.telemetry is not None
            and exec_result.telemetry.fallback_triggered
        ):
            return PhysicalOptimizationResult(
                sql=unhinted_sql,
                raw_hint_output=raw_output,
                clean_hint=clean_hint_str,
                validation_result=validation_result,
                is_valid=True,
                execution_result=exec_result,
                is_verified=False,
                speedup_ratio=None,
                diagnostic_error="Adaptive timeout fallback triggered; default plan returned",
                baseline_profile=baseline_profile,
            )

        # 9. Post-Execution Plan Inspection & Hint-Application Verification
        plan_json = (
            exec_result.telemetry.plan_json
            if exec_result.telemetry is not None
            else None
        )
        if plan_json:
            verification_status = self.verifier.verify(
                parsed_hints=validation_result.parsed_hints,
                plan_json=plan_json,
            )
        else:
            verification_status = HintVerificationStatus(
                is_verified=False,
                hint_ignored=True,
                diagnostics=["No execution plan available in telemetry"],
            )

        is_verified = verification_status.is_verified and not verification_status.hint_ignored

        # 10. Differential Telemetry
        diff_telemetry = None
        speedup_ratio = None
        if (
            baseline_profile is not None
            and exec_result.telemetry is not None
        ):
            diff_telemetry = self.telemetry_calculator.compute(
                baseline_telemetry=baseline_profile.telemetry,
                hinted_telemetry=exec_result.telemetry,
                is_verified=is_verified,
                fallback_triggered=exec_result.telemetry.fallback_triggered,
            )
            speedup_ratio = diff_telemetry.speedup_ratio

        return PhysicalOptimizationResult(
            sql=unhinted_sql,
            raw_hint_output=raw_output,
            clean_hint=clean_hint_str,
            validation_result=validation_result,
            is_valid=True,
            execution_result=exec_result,
            verification_status=verification_status,
            is_verified=is_verified,
            differential_telemetry=diff_telemetry,
            speedup_ratio=speedup_ratio,
            baseline_profile=baseline_profile,
        )
