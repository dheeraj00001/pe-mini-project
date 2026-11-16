from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from sql_query_planning.protegi.models import OptimizationPhase, PromptCandidate


class LineageTracer:
    """Records prompt candidate lineages, mutation directives, rewards, and UCB trajectories to JSONL files."""

    def __init__(self, trace_file: Optional[Union[str, Path]] = None):
        self.trace_file = Path(trace_file) if trace_file is not None else None
        self.history: list[dict[str, Any]] = []

    def record_step(
        self,
        step: int,
        phase: Union[OptimizationPhase, str],
        candidates: Sequence[PromptCandidate],
        active_ids: set[str],
        best_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Records a snapshot of all evaluated candidates in a step to the JSONL trace."""
        timestamp = datetime.now(timezone.utc).isoformat()
        phase_str = phase.value if isinstance(phase, OptimizationPhase) else str(phase)
        step_records: list[dict[str, Any]] = []

        for cand in candidates:
            rec: dict[str, Any] = {
                "step": step,
                "timestamp": timestamp,
                "phase": phase_str,
                "candidate_id": cand.id,
                "parent_id": cand.parent_id,
                "generation": cand.generation,
                "lineage": list(cand.lineage),
                "mutation_directive": cand.mutation_directive,
                "eval_count": cand.eval_count,
                "cumulative_reward": cand.cumulative_reward,
                "mean_reward": cand.mean_reward,
                "reward_history": list(cand.reward_history),
                "recent_reward": cand.reward_history[-1] if cand.reward_history else None,
                "ucb_score": cand.ucb_score,
                "is_active": cand.id in active_ids,
                "is_best": cand.id == best_id,
                "operational_directives": cand.operational_directives,
                "exemplar_count": len(cand.exemplar_bank),
                "metadata": cand.metadata,
            }
            step_records.append(rec)
            self.history.append(rec)

        if self.trace_file is not None:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_file, "a", encoding="utf-8") as f:
                for rec in step_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return step_records

    def get_history(self) -> list[dict[str, Any]]:
        """Returns the full chronological trace history."""
        return list(self.history)

    def export_jsonl(self, path: Union[str, Path]) -> None:
        """Exports the recorded traces to an explicit JSONL file path."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for rec in self.history:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
