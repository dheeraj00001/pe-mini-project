from __future__ import annotations
from enum import Enum
import uuid
from typing import Any, Optional, Union
from pydantic import BaseModel, Field, field_validator

from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.optimizer.models import PhysicalPrompt, PhysicalPromptExemplar


class OptimizationPhase(str, Enum):
    """The optimization stage under execution."""

    SEMANTIC = "semantic"
    PHYSICAL = "physical"


class PromptCandidate(BaseModel):
    """A discrete version of the target prompt evaluated and maintained within the beam search pool."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    operational_directives: str = Field(
        description="Explicit behavioral rules, schema grounding instructions, and physical operator heuristics."
    )
    exemplar_bank: list[Union[PromptExemplar, PhysicalPromptExemplar, dict[str, Any]]] = (
        Field(
            default_factory=list,
            description="Curated set of few-shot demonstration pairs embedded in the target prompt.",
        )
    )
    generation: int = Field(default=0, description="Beam search generation/iteration count.")
    parent_id: Optional[str] = Field(default=None, description="Identifier of parent prompt candidate.")
    mutation_directive: Optional[str] = Field(
        default=None,
        description="Directional mutation directive that produced this candidate.",
    )
    phase: OptimizationPhase = Field(
        default=OptimizationPhase.SEMANTIC,
        description="Target optimization phase (semantic SQL or physical query planning).",
    )
    eval_count: int = Field(default=0, description="Total number of evaluations/mini-batches evaluated ($n_i$).")
    cumulative_reward: float = Field(default=0.0, description="Sum of empirical rewards received.")
    mean_reward: float = Field(default=0.0, description="Empirical mean reward (\\bar{R}_i).")
    reward_history: list[float] = Field(
        default_factory=list,
        description="Chronological record of individual mini-batch rewards received.",
    )
    ucb_score: Optional[float] = Field(default=None, description="Upper Confidence Bound selection score.")
    lineage: list[str] = Field(
        default_factory=list,
        description="Ancestral lineage chain of candidate IDs from root to this candidate.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary execution or optimizer telemetry metadata.",
    )
    is_frozen: bool = Field(
        default=False,
        description="Flag indicating if the prompt candidate is frozen/immutable.",
    )

    @field_validator("operational_directives", mode="before")
    @classmethod
    def validate_directives_non_empty(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("Operational directives must be a string.")
        stripped = v.strip()
        if not stripped:
            raise ValueError("Operational directives cannot be empty.")
        return stripped

    def record_reward(self, reward: float) -> None:
        """Records an evaluation reward and updates cumulative and mean rewards."""
        if self.is_frozen:
            from sql_query_planning.pipeline.exceptions import PromptFreezingError
            raise PromptFreezingError(f"Candidate {self.id} is frozen and immutable; cannot record reward.")
        r_float = float(reward)
        self.eval_count += 1
        self.reward_history.append(r_float)
        self.cumulative_reward += r_float
        self.mean_reward = self.cumulative_reward / self.eval_count

    @classmethod
    def from_semantic_prompt(
        cls,
        prompt: SemanticPrompt,
        candidate_id: Optional[str] = None,
        generation: int = 0,
        parent_id: Optional[str] = None,
        lineage: Optional[list[str]] = None,
    ) -> PromptCandidate:
        """Constructs a PromptCandidate from a SemanticPrompt."""
        cid = candidate_id or str(uuid.uuid4())[:8]
        return cls(
            id=cid,
            operational_directives=prompt.operational_directives,
            exemplar_bank=list(prompt.exemplars),
            generation=generation,
            parent_id=parent_id,
            lineage=list(lineage or []),
            phase=OptimizationPhase.SEMANTIC,
        )

    def to_semantic_prompt(self) -> SemanticPrompt:
        """Converts candidate to a SemanticPrompt for SQL generation."""
        converted_exemplars: list[PromptExemplar] = []
        for ex in self.exemplar_bank:
            if isinstance(ex, PromptExemplar):
                converted_exemplars.append(ex)
            elif isinstance(ex, dict):
                converted_exemplars.append(PromptExemplar(**ex))
            elif hasattr(ex, "question") and hasattr(ex, "sql"):
                converted_exemplars.append(
                    PromptExemplar(
                        question=getattr(ex, "question"),
                        sql=getattr(ex, "sql"),
                        explanation=getattr(ex, "explanation", None),
                    )
                )
        return SemanticPrompt(
            operational_directives=self.operational_directives,
            exemplars=converted_exemplars,
        )

    @classmethod
    def from_physical_prompt(
        cls,
        prompt: PhysicalPrompt,
        candidate_id: Optional[str] = None,
        generation: int = 0,
        parent_id: Optional[str] = None,
        lineage: Optional[list[str]] = None,
    ) -> PromptCandidate:
        """Constructs a PromptCandidate from a PhysicalPrompt."""
        cid = candidate_id or str(uuid.uuid4())[:8]
        return cls(
            id=cid,
            operational_directives=prompt.operational_directives,
            exemplar_bank=list(prompt.exemplars),
            generation=generation,
            parent_id=parent_id,
            lineage=list(lineage or []),
            phase=OptimizationPhase.PHYSICAL,
        )

    def to_physical_prompt(self) -> PhysicalPrompt:
        """Converts candidate to a PhysicalPrompt for physical plan optimization."""
        converted_exemplars: list[PhysicalPromptExemplar] = []
        for ex in self.exemplar_bank:
            if isinstance(ex, PhysicalPromptExemplar):
                converted_exemplars.append(ex)
            elif isinstance(ex, dict):
                converted_exemplars.append(PhysicalPromptExemplar(**ex))
            elif hasattr(ex, "sql") and hasattr(ex, "hints"):
                converted_exemplars.append(
                    PhysicalPromptExemplar(
                        sql=getattr(ex, "sql"),
                        baseline_plan_summary=getattr(ex, "baseline_plan_summary", None),
                        hints=getattr(ex, "hints"),
                        explanation=getattr(ex, "explanation", None),
                    )
                )
        return PhysicalPrompt(
            operational_directives=self.operational_directives,
            exemplars=converted_exemplars,
        )
