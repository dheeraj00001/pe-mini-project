from __future__ import annotations
from typing import Any, Sequence, Union

from sql_query_planning.generator.models import ExecutionAccuracyResult
from sql_query_planning.optimizer.models import PhysicalOptimizationResult

DEFAULT_MAX_SPEEDUP: float = 10.0


def compute_semantic_accuracy_reward(
    result: Union[bool, int, float, ExecutionAccuracyResult],
) -> float:
    """Computes binary execution accuracy reward (EX \\in {0, 1}) for a single query instance."""
    if isinstance(result, ExecutionAccuracyResult):
        return 1.0 if result.is_match else 0.0
    if hasattr(result, "is_match"):
        return 1.0 if getattr(result, "is_match") else 0.0
    if hasattr(result, "is_correct"):
        return 1.0 if getattr(result, "is_correct") else 0.0
    if hasattr(result, "execution_accuracy") and getattr(result, "execution_accuracy") is not None:
        return 1.0 if float(getattr(result, "execution_accuracy")) >= 1.0 else 0.0
    if isinstance(result, bool):
        return 1.0 if result else 0.0
    return 1.0 if float(result) >= 1.0 else 0.0


def compute_semantic_reward(
    results: Sequence[Union[bool, int, float, ExecutionAccuracyResult]],
) -> float:
    """Computes Phase 1 semantic reward: R_semantic = EX.
    
    Returns the fraction of validation mini-batch queries returning identical tabular results
    to benchmark ground truth.
    """
    if not results:
        return 0.0
    total_score = sum(compute_semantic_accuracy_reward(r) for r in results)
    return total_score / len(results)


def compute_physical_evaluation_reward(
    execution_accuracy: Union[bool, float],
    is_verified: bool,
    baseline_latency_ms: Union[float, None],
    hinted_latency_ms: Union[float, None],
    timed_out: bool = False,
    hint_ignored: bool = False,
    max_speedup: float = DEFAULT_MAX_SPEEDUP,
) -> float:
    """Computes Phase 2 physical reward for an individual query execution:
    
    R_physical = I(EX=1 and verified) * min(T_default / T_hinted, MAX_SPEEDUP)
    
    Penalizes timeouts, plan regressions (T_hinted > T_default), and ignored hints with zero reward.
    When T_hinted == T_default, awards 1.0 (neutral speedup, no regression).
    """
    ex_score = 1.0 if (execution_accuracy is True or float(execution_accuracy) >= 1.0) else 0.0
    if ex_score < 1.0:
        return 0.0

    if not is_verified or hint_ignored:
        return 0.0

    if timed_out:
        return 0.0

    if baseline_latency_ms is None or hinted_latency_ms is None:
        return 0.0

    if baseline_latency_ms <= 0.0:
        return 0.0

    if hinted_latency_ms <= 0.0:
        return float(max_speedup)

    # Penalize plan regressions (hinted latency strictly slower than baseline latency) with zero reward
    if hinted_latency_ms > baseline_latency_ms:
        return 0.0

    speedup = baseline_latency_ms / hinted_latency_ms
    return min(float(speedup), float(max_speedup))


def compute_physical_reward(
    batch_evaluations: Sequence[Union[dict[str, Any], PhysicalOptimizationResult, Any]],
    max_speedup: float = DEFAULT_MAX_SPEEDUP,
) -> float:
    """Computes Phase 2 physical reward across a validation mini-batch."""
    if not batch_evaluations:
        return 0.0

    total_reward = 0.0
    for item in batch_evaluations:
        if isinstance(item, dict):
            ex = item.get("ex", item.get("execution_accuracy", 1.0))
            verified = item.get("verified", item.get("is_verified", False))
            hint_ignored = item.get("hint_ignored", False)
            base_t = item.get("base_t", item.get("baseline_latency_ms", None))
            hint_t = item.get("hint_t", item.get("hinted_latency_ms", None))
            timed_out = item.get("timed_out", item.get("fallback_triggered", False))
            total_reward += compute_physical_evaluation_reward(
                execution_accuracy=ex,
                is_verified=verified,
                baseline_latency_ms=base_t,
                hinted_latency_ms=hint_t,
                timed_out=timed_out,
                hint_ignored=hint_ignored,
                max_speedup=max_speedup,
            )
        elif isinstance(item, PhysicalOptimizationResult):
            ver_status = item.verification_status
            is_ver = (
                ver_status.is_verified
                if ver_status is not None
                else bool(item.is_verified)
            )
            hint_ignored = ver_status.hint_ignored if ver_status is not None else False
            timed_out = False
            if item.execution_result and item.execution_result.telemetry:
                timed_out = bool(item.execution_result.telemetry.fallback_triggered)
            base_t = (
                item.differential_telemetry.baseline_time_ms
                if item.differential_telemetry
                else None
            )
            hint_t = (
                item.differential_telemetry.hinted_time_ms
                if item.differential_telemetry
                else None
            )
            total_reward += compute_physical_evaluation_reward(
                execution_accuracy=1.0,  # Stage 2 operates on verified correct SQL
                is_verified=is_ver,
                baseline_latency_ms=base_t,
                hinted_latency_ms=hint_t,
                timed_out=timed_out,
                hint_ignored=hint_ignored,
                max_speedup=max_speedup,
            )
        else:
            # Generic object with attributes
            ex = getattr(item, "execution_accuracy", 1.0)
            verified = getattr(item, "is_verified", False)
            hint_ignored = getattr(item, "hint_ignored", False)
            base_t = getattr(item, "baseline_latency_ms", None)
            hint_t = getattr(item, "hinted_latency_ms", None)
            timed_out = getattr(item, "timed_out", False)
            total_reward += compute_physical_evaluation_reward(
                execution_accuracy=ex,
                is_verified=verified,
                baseline_latency_ms=base_t,
                hinted_latency_ms=hint_t,
                timed_out=timed_out,
                hint_ignored=hint_ignored,
                max_speedup=max_speedup,
            )

    return total_reward / len(batch_evaluations)
