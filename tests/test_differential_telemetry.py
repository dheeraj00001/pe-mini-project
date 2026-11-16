from sql_query_planning.executor.models import ExecutionTelemetry
from sql_query_planning.optimizer.telemetry import DifferentialTelemetryCalculator


def test_differential_telemetry_computation_verified():
    calculator = DifferentialTelemetryCalculator()

    baseline = ExecutionTelemetry(
        actual_total_time_ms=50.0,
        planning_time_ms=2.0,
        shared_hit_blocks=100,
        shared_read_blocks=50,
        fallback_triggered=False,
        plan_json={
            "Plan": {
                "Node Type": "Nested Loop",
                "Plans": [
                    {"Node Type": "Seq Scan", "Alias": "d"},
                    {"Node Type": "Seq Scan", "Alias": "e"},
                ],
            }
        },
    )

    hinted = ExecutionTelemetry(
        actual_total_time_ms=10.0,
        planning_time_ms=1.5,
        shared_hit_blocks=80,
        shared_read_blocks=10,
        fallback_triggered=False,
        plan_json={
            "Plan": {
                "Node Type": "Hash Join",
                "Plans": [
                    {"Node Type": "Index Scan", "Alias": "e", "Index Name": "idx_emp_dept"},
                    {"Node Type": "Hash", "Plans": [{"Node Type": "Seq Scan", "Alias": "d"}]},
                ],
            }
        },
    )

    diff = calculator.compute(
        baseline_telemetry=baseline,
        hinted_telemetry=hinted,
        is_verified=True,
        fallback_triggered=False,
    )

    assert diff.baseline_time_ms == 50.0
    assert diff.hinted_time_ms == 10.0
    assert diff.speedup_ratio == 5.0
    assert diff.runtime_delta_ms == 40.0
    assert diff.shared_hit_reduction == 20
    assert diff.shared_read_reduction == 40
    assert diff.join_tree_changed is True
    assert len(diff.operator_diffs) > 0


def test_differential_telemetry_rejects_speedup_when_unverified():
    calculator = DifferentialTelemetryCalculator()

    baseline = ExecutionTelemetry(actual_total_time_ms=50.0)
    hinted = ExecutionTelemetry(actual_total_time_ms=10.0)

    # When hints were ignored by planner
    diff = calculator.compute(
        baseline_telemetry=baseline,
        hinted_telemetry=hinted,
        is_verified=False,
        fallback_triggered=False,
    )

    assert diff.speedup_ratio is None


def test_differential_telemetry_rejects_speedup_when_fallback_triggered():
    calculator = DifferentialTelemetryCalculator()

    baseline = ExecutionTelemetry(actual_total_time_ms=50.0)
    hinted = ExecutionTelemetry(actual_total_time_ms=50.0, fallback_triggered=True)

    diff = calculator.compute(
        baseline_telemetry=baseline,
        hinted_telemetry=hinted,
        is_verified=True,
        fallback_triggered=True,
    )

    assert diff.speedup_ratio is None
