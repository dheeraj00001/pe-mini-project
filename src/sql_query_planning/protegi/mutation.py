from __future__ import annotations
import json
import logging
import re
import uuid
from typing import Any, Optional, Sequence, Union

from sql_query_planning.critic.models import (
    PhysicalDiagnosticGradient,
    SemanticDiagnosticGradient,
)
from sql_query_planning.optimizer.backend import (
    GemmaModelBackend,
    MockGemmaModelBackend,
)
from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate

logger = logging.getLogger(__name__)


class MutationPromptFormatter:
    """Formats prompt mutation requests for Gemma 4 E4B containing parent prompts and aggregated gradients."""

    def format(
        self,
        parent: PromptCandidate,
        diagnostic_gradients: Sequence[
            Union[SemanticDiagnosticGradient, PhysicalDiagnosticGradient, dict[str, Any]]
        ],
        k: int = 3,
    ) -> str:
        sections: list[str] = [
            "# Prompt Mutation Directive: ProTeGi Natural Language Gradient Descent",
            (
                f"You are the Optimizer LLM (Gemma 4 E4B). Your task is to refine a prompt candidate "
                f"for {parent.phase.value} SQL query planning by applying diagnostic textual gradients "
                f"in the opposite semantic direction of diagnosed execution errors."
            ),
            f"## Parent Candidate Context",
            f"- Candidate ID: {parent.id}",
            f"- Generation: {parent.generation}",
            f"- Optimization Phase: {parent.phase.value}",
            f"\n### Active Operational Directives:\n{parent.operational_directives.strip()}",
        ]

        if parent.exemplar_bank:
            sections.append("\n### Active Exemplar Bank:")
            for idx, ex in enumerate(parent.exemplar_bank, start=1):
                if isinstance(ex, dict):
                    q = ex.get("question", ex.get("sql", "N/A"))
                    ans = ex.get("sql", ex.get("hints", "N/A"))
                    sections.append(f"Exemplar {idx}:\n  Input: {q}\n  Output: {ans}")
                elif hasattr(ex, "question") and hasattr(ex, "sql"):
                    sections.append(
                        f"Exemplar {idx}:\n  Question: {ex.question}\n  SQL: {ex.sql}"
                    )
                elif hasattr(ex, "sql") and hasattr(ex, "hints"):
                    sections.append(
                        f"Exemplar {idx}:\n  SQL: {ex.sql}\n  Hints: {ex.hints}"
                    )

        sections.append("\n## Aggregated Diagnostic Textual Gradients (Critic LLM Feedback):")
        if not diagnostic_gradients:
            sections.append(
                "No failure gradients detected in the current validation mini-batch. "
                "Explore constructive stylistic, syntactic, or heuristic refinements."
            )
        else:
            for idx, grad in enumerate(diagnostic_gradients, start=1):
                if isinstance(grad, SemanticDiagnosticGradient):
                    sections.append(
                        f"--- Diagnostic Gradient {idx} ---\n"
                        f"Failure Symptom: {grad.failure_symptom}\n"
                        f"Root Cause Analysis: {grad.root_cause_analysis}\n"
                        f"Prompt Deficiency: {grad.prompt_deficiency}\n"
                        f"Directional Mutation Directive: {grad.directional_mutation_directive}"
                    )
                elif isinstance(grad, PhysicalDiagnosticGradient):
                    sections.append(
                        f"--- Diagnostic Gradient {idx} ---\n"
                        f"Performance Symptom: {grad.performance_symptom}\n"
                        f"Root Cause Analysis: {grad.root_cause_analysis}\n"
                        f"Prompt Deficiency: {grad.prompt_deficiency}\n"
                        f"Directional Mutation Directive: {grad.directional_mutation_directive}"
                    )
                elif isinstance(grad, dict):
                    sym = grad.get("failure_symptom", grad.get("performance_symptom", "N/A"))
                    cause = grad.get("root_cause_analysis", "N/A")
                    defic = grad.get("prompt_deficiency", "N/A")
                    direc = grad.get("directional_mutation_directive", "N/A")
                    sections.append(
                        f"--- Diagnostic Gradient {idx} ---\n"
                        f"Symptom: {sym}\n"
                        f"Root Cause Analysis: {cause}\n"
                        f"Prompt Deficiency: {defic}\n"
                        f"Directional Mutation Directive: {direc}"
                    )

        sections.append(
            f"\n## Instruction:\n"
            f"Generate {k} distinct mutated prompt variants by editing operational directives "
            f"or substituting deficient few-shot exemplars to resolve the diagnosed failure modes.\n"
            f"Provide the output strictly in valid JSON format enclosed in a ```json markdown block:\n"
            "```json\n"
            "{\n"
            '  "mutated_variants": [\n'
            "    {\n"
            '      "operational_directives": "<Updated full directives string>",\n'
            '      "mutation_directive": "<Explanation of specific mutation applied>",\n'
            '      "exemplars": [<Optional list of updated exemplars>]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```"
        )

        return "\n\n".join(sections).strip()


class MutationResponseParser:
    """Parses and validates LLM mutation completions into discrete PromptCandidate instances."""

    def _extract_json(self, raw_text: str) -> dict[str, Any]:
        cleaned = raw_text.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            try:
                return json.loads(fence_match.group(1))
            except json.JSONDecodeError:
                pass

        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            candidate_json = cleaned[first_brace : last_brace + 1]
            try:
                return json.loads(candidate_json)
            except json.JSONDecodeError:
                pass

        return json.loads(cleaned)

    def parse(
        self,
        raw_response: str,
        parent_candidate: PromptCandidate,
        target_k: int = 3,
    ) -> list[PromptCandidate]:
        variants_data: list[dict[str, Any]] = []
        try:
            parsed = self._extract_json(raw_response)
            if isinstance(parsed, dict):
                variants_data = parsed.get("mutated_variants", parsed.get("variants", []))
            elif isinstance(parsed, list):
                variants_data = parsed
        except Exception as err:
            logger.warning("Failed to decode JSON from mutation response: %s", err)
            variants_data = []

        mutated_candidates: list[PromptCandidate] = []
        parent_lineage = list(parent_candidate.lineage)
        if parent_candidate.id not in parent_lineage:
            parent_lineage.append(parent_candidate.id)

        for v_data in variants_data:
            if not isinstance(v_data, dict):
                continue
            directives = v_data.get("operational_directives", "").strip()
            if not directives:
                continue

            mutation_directive = v_data.get("mutation_directive")
            exemplars = v_data.get("exemplars")
            if exemplars is None or not isinstance(exemplars, list):
                exemplars = list(parent_candidate.exemplar_bank)

            candidate = PromptCandidate(
                id=str(uuid.uuid4())[:8],
                operational_directives=directives,
                exemplar_bank=exemplars,
                generation=parent_candidate.generation + 1,
                parent_id=parent_candidate.id,
                mutation_directive=mutation_directive,
                phase=parent_candidate.phase,
                lineage=parent_lineage,
            )
            mutated_candidates.append(candidate)

        # Ensure exactly target_k variants by synthesizing variations if LLM returned fewer
        while len(mutated_candidates) < target_k:
            variant_idx = len(mutated_candidates) + 1
            synthetic_directive = (
                f"{parent_candidate.operational_directives}\n"
                f"- Heuristic refinement {variant_idx}: verify schema constraints and table relationships."
            )
            candidate = PromptCandidate(
                id=str(uuid.uuid4())[:8],
                operational_directives=synthetic_directive,
                exemplar_bank=list(parent_candidate.exemplar_bank),
                generation=parent_candidate.generation + 1,
                parent_id=parent_candidate.id,
                mutation_directive=f"Synthetic heuristic mutation {variant_idx}",
                phase=parent_candidate.phase,
                lineage=parent_lineage,
            )
            mutated_candidates.append(candidate)

        return mutated_candidates[:target_k]


class PromptMutationEngine:
    """Prompt mutation engine powered by Gemma 4 E4B generating k prompt variants."""

    def __init__(
        self,
        model_backend: Optional[GemmaModelBackend] = None,
        formatter: Optional[MutationPromptFormatter] = None,
        parser: Optional[MutationResponseParser] = None,
    ):
        self.model_backend = model_backend or MockGemmaModelBackend()
        self.formatter = formatter or MutationPromptFormatter()
        self.parser = parser or MutationResponseParser()

    def mutate(
        self,
        parent_candidate: PromptCandidate,
        diagnostic_gradients: Sequence[
            Union[SemanticDiagnosticGradient, PhysicalDiagnosticGradient, dict[str, Any]]
        ],
        k: int = 3,
        temperature: float = 0.7,
    ) -> list[PromptCandidate]:
        """Applies aggregated diagnostic gradients to generate k mutated prompt variants."""
        prompt_str = self.formatter.format(
            parent=parent_candidate,
            diagnostic_gradients=diagnostic_gradients,
            k=k,
        )
        raw_output = self.model_backend.generate(prompt_str, temperature=temperature)
        return self.parser.parse(
            raw_response=raw_output,
            parent_candidate=parent_candidate,
            target_k=k,
        )
