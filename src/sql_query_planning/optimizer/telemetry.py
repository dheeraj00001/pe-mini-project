"""Differential Telemetry Calculator comparing baseline vs hinted query execution."""

from __future__ import annotations
import logging
from typing import Optional
from sql_query_planning.catalog.plan_parser import ExplainPlanParser
from sql_query_planning.executor.models import ExecutionTelemetry
from sql_query_planning.optimizer.models import DifferentialTelemetry

logger = logging.getLogger(__name__)


class DifferentialTelemetryCalculator:
    """Computes differential speedup, buffer read/hit reductions, and join tree differences."""

    @classmethod
    def compute(
        cls,
        baseline_telemetry: ExecutionTelemetry,
        hinted_telemetry: ExecutionTelemetry,
        is_verified: bool,
        fallback_triggered: bool,
    ) -> DifferentialTelemetry:
        """Computes differential performance metrics between unhinted baseline and hinted execution."""
        baseline_time_ms = float(baseline_telemetry.actual_total_time_ms)
        hinted_time_ms = float(hinted_telemetry.actual_total_time_ms)
        runtime_delta_ms = baseline_time_ms - hinted_time_ms

        # Speedup ratio is ONLY valid if execution was verified and no fallback occurred
        speedup_ratio: Optional[float] = None
        if is_verified and not fallback_triggered:
            denom = max(hinted_time_ms, 0.001)
            speedup_ratio = round(baseline_time_ms / denom, 4)

        b_hit = int(baseline_telemetry.shared_hit_blocks)
        h_hit = int(hinted_telemetry.shared_hit_blocks)
        shared_hit_reduction = b_hit - h_hit

        b_read = int(baseline_telemetry.shared_read_blocks)
        h_read = int(hinted_telemetry.shared_read_blocks)
        shared_read_reduction = b_read - h_read

        # Compare execution plan trees
        baseline_join_tree: Optional[str] = None
        hinted_join_tree: Optional[str] = None
        join_tree_changed = False
        operator_diffs: list[str] = []
        scan_diffs: list[str] = []

        if baseline_telemetry.plan_json and hinted_telemetry.plan_json:
            try:
                b_tree = ExplainPlanParser.parse(baseline_telemetry.plan_json)
                h_tree = ExplainPlanParser.parse(hinted_telemetry.plan_json)

                baseline_join_tree = b_tree.join_tree_expression
                hinted_join_tree = h_tree.join_tree_expression
                join_tree_changed = baseline_join_tree != hinted_join_tree

                # Compare join operators
                b_ops = [op.operator for op in b_tree.join_operators]
                h_ops = [op.operator for op in h_tree.join_operators]
                if b_ops != h_ops:
                    operator_diffs.append(
                        f"Join operators shifted: {b_ops} -> {h_ops}"
                    )

                # Compare scan methods
                all_aliases = set(b_tree.scan_methods.keys()) | set(h_tree.scan_methods.keys())
                for alias in sorted(all_aliases):
                    b_scan = b_tree.scan_methods.get(alias)
                    h_scan = h_tree.scan_methods.get(alias)
                    if b_scan and h_scan:
                        b_desc = f"{b_scan.scan_type}" + (f" using {b_scan.index_name}" if b_scan.index_name else "")
                        h_desc = f"{h_scan.scan_type}" + (f" using {h_scan.index_name}" if h_scan.index_name else "")
                        if b_desc != h_desc:
                            scan_diffs.append(
                                f"Table '{alias}' scan shifted from '{b_desc}' to '{h_desc}'"
                            )
            except Exception as plan_diff_err:
                logger.debug("Failed to diff execution plan trees: %s", plan_diff_err)

        return DifferentialTelemetry(
            baseline_time_ms=baseline_time_ms,
            hinted_time_ms=hinted_time_ms,
            speedup_ratio=speedup_ratio,
            runtime_delta_ms=runtime_delta_ms,
            baseline_shared_hit_blocks=b_hit,
            hinted_shared_hit_blocks=h_hit,
            shared_hit_reduction=shared_hit_reduction,
            baseline_shared_read_blocks=b_read,
            hinted_shared_read_blocks=h_read,
            shared_read_reduction=shared_read_reduction,
            baseline_join_tree=baseline_join_tree,
            hinted_join_tree=hinted_join_tree,
            join_tree_changed=join_tree_changed,
            operator_diffs=operator_diffs,
            scan_diffs=scan_diffs,
        )
