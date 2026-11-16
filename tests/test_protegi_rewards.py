import pytest

from sql_query_planning.generator.models import ExecutionAccuracyResult
from sql_query_planning.optimizer.models import HintVerificationStatus, PhysicalOptimizationResult
from sql_query_planning.protegi.rewards import (
    DEFAULT_MAX_SPEEDUP,
    compute_physical_evaluation_reward,
    compute_physical_reward,
    compute_semantic_accuracy_reward,
    compute_semantic_reward,
)


def test_compute_semantic_accuracy_reward_single():
    assert compute_semantic_accuracy_reward(True) == 1.0
    assert compute_semantic_accuracy_reward(False) == 0.0

    res_true = ExecutionAccuracyResult(
        is_match=True,
        candidate_row_count=5,
        gold_row_count=5,
    )
    assert compute_semantic_accuracy_reward(res_true) == 1.0

    res_false = ExecutionAccuracyResult(
        is_match=False,
        candidate_row_count=3,
        gold_row_count=5,
        reason="Mismatched rows",
    )
    assert compute_semantic_accuracy_reward(res_false) == 0.0


def test_compute_semantic_reward_batch():
    results = [
        ExecutionAccuracyResult(is_match=True, candidate_row_count=1, gold_row_count=1),
        ExecutionAccuracyResult(is_match=True, candidate_row_count=2, gold_row_count=2),
        ExecutionAccuracyResult(is_match=False, candidate_row_count=0, gold_row_count=2),
        ExecutionAccuracyResult(is_match=True, candidate_row_count=4, gold_row_count=4),
    ]
    # 3 correct out of 4 = 0.75
    assert compute_semantic_reward(results) == pytest.approx(0.75)


def test_compute_semantic_reward_empty_batch():
    assert compute_semantic_reward([]) == 0.0


def test_compute_physical_evaluation_reward_speedup():
    # EX=1, verified=True, baseline=100ms, hinted=50ms -> 2.0x speedup
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=True,
        baseline_latency_ms=100.0,
        hinted_latency_ms=50.0,
        timed_out=False,
    )
    assert reward == pytest.approx(2.0)


def test_compute_physical_evaluation_reward_neutral_speedup():
    # EX=1, verified=True, baseline=100ms, hinted=100ms (no speedup, no regression) -> 1.0
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=True,
        baseline_latency_ms=100.0,
        hinted_latency_ms=100.0,
        timed_out=False,
    )
    assert reward == pytest.approx(1.0)


def test_compute_physical_evaluation_reward_hint_ignored_zero():
    # EX=1, verified=True, but hint_ignored=True -> Zero reward
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=True,
        baseline_latency_ms=100.0,
        hinted_latency_ms=50.0,
        timed_out=False,
        hint_ignored=True,
    )
    assert reward == 0.0


def test_compute_physical_evaluation_reward_capped_at_max_speedup():
    # EX=1, verified=True, baseline=1000ms, hinted=10ms -> 100x speedup, capped at MAX_SPEEDUP (10.0)
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=True,
        baseline_latency_ms=1000.0,
        hinted_latency_ms=10.0,
        timed_out=False,
        max_speedup=10.0,
    )
    assert reward == pytest.approx(10.0)


def test_compute_physical_evaluation_reward_semantic_failure_zero():
    # EX=0 -> Zero reward
    reward = compute_physical_evaluation_reward(
        execution_accuracy=0.0,
        is_verified=True,
        baseline_latency_ms=100.0,
        hinted_latency_ms=20.0,
        timed_out=False,
    )
    assert reward == 0.0


def test_compute_physical_evaluation_reward_ignored_hints_zero():
    # EX=1, is_verified=False (ignored hint) -> Zero reward
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=False,
        baseline_latency_ms=100.0,
        hinted_latency_ms=20.0,
        timed_out=False,
    )
    assert reward == 0.0


def test_compute_physical_evaluation_reward_timeout_zero():
    # EX=1, timed_out=True -> Zero reward
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=True,
        baseline_latency_ms=100.0,
        hinted_latency_ms=200.0,
        timed_out=True,
    )
    assert reward == 0.0


def test_compute_physical_evaluation_reward_plan_regression_zero():
    # EX=1, verified=True, baseline=100ms, hinted=150ms (regression) -> Zero reward
    reward = compute_physical_evaluation_reward(
        execution_accuracy=1.0,
        is_verified=True,
        baseline_latency_ms=100.0,
        hinted_latency_ms=150.0,
        timed_out=False,
    )
    assert reward == 0.0


def test_compute_physical_evaluation_reward_from_result_object():
    from sql_query_planning.optimizer.models import DifferentialTelemetry

    ver_status = HintVerificationStatus(
        is_verified=True,
    )
    diff_telemetry = DifferentialTelemetry(
        baseline_time_ms=200.0,
        hinted_time_ms=80.0,
        speedup_ratio=2.5,
    )
    opt_result = PhysicalOptimizationResult(
        sql="SELECT * FROM t1 JOIN t2 ON t1.id = t2.id",
        raw_hint_output="/*+ HashJoin(t1 t2) */",
        clean_hint="/*+ HashJoin(t1 t2) */",
        is_valid=True,
        is_verified=True,
        verification_status=ver_status,
        differential_telemetry=diff_telemetry,
    )
    # Speedup: 200 / 80 = 2.5
    reward = compute_physical_reward([opt_result])
    assert reward == pytest.approx(2.5)


def test_compute_physical_reward_batch():
    batch = [
        {"ex": 1.0, "verified": True, "base_t": 100.0, "hint_t": 50.0, "timed_out": False}, # reward: 2.0
        {"ex": 1.0, "verified": True, "base_t": 100.0, "hint_t": 25.0, "timed_out": False}, # reward: 4.0
        {"ex": 0.0, "verified": True, "base_t": 100.0, "hint_t": 20.0, "timed_out": False}, # reward: 0.0
        {"ex": 1.0, "verified": False, "base_t": 100.0, "hint_t": 20.0, "timed_out": False}, # reward: 0.0
    ]
    # Sum: 2.0 + 4.0 + 0 + 0 = 6.0 / 4 = 1.5
    avg_reward = compute_physical_reward(batch)
    assert avg_reward == pytest.approx(1.5)
