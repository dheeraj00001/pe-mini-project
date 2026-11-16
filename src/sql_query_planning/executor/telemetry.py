from typing import Any, Union
from sql_query_planning.executor.models import ExecutionTelemetry

class ExplainTelemetryParser:
    """Parses PostgreSQL EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) payloads."""

    @classmethod
    def parse(cls, payload: Union[list[dict[str, Any]], dict[str, Any]]) -> ExecutionTelemetry:
        if isinstance(payload, list):
            if not payload:
                return ExecutionTelemetry()
            root = payload[0]
        else:
            root = payload

        planning_time_ms = float(root.get("Planning Time", 0.0))
        execution_time_ms = float(
            root.get("Execution Time", root.get("Total Runtime", 0.0))
        )

        plan = root.get("Plan", {})
        if execution_time_ms == 0.0 and "Actual Total Time" in plan:
            execution_time_ms = float(plan.get("Actual Total Time", 0.0))

        shared_hit_blocks = 0
        shared_read_blocks = 0
        peak_memory_bytes = 0

        # Recursive traversal of the plan tree
        def traverse_node(node: dict[str, Any]) -> None:
            nonlocal shared_hit_blocks, shared_read_blocks, peak_memory_bytes

            shared_hit_blocks += int(node.get("Shared Hit Blocks", 0))
            shared_read_blocks += int(node.get("Shared Read Blocks", 0))

            # Peak memory usage (often reported in kB by Hash nodes)
            if "Peak Memory Usage" in node:
                mem_kb = int(node["Peak Memory Usage"])
                peak_memory_bytes = max(peak_memory_bytes, mem_kb * 1024)

            # Sort space used (e.g., quicksort in memory)
            if node.get("Sort Space Type") == "Memory" and "Sort Space Used" in node:
                sort_kb = int(node["Sort Space Used"])
                peak_memory_bytes = max(peak_memory_bytes, sort_kb * 1024)

            for child in node.get("Plans", []):
                traverse_node(child)

        if plan:
            traverse_node(plan)

        return ExecutionTelemetry(
            actual_total_time_ms=execution_time_ms,
            planning_time_ms=planning_time_ms,
            shared_hit_blocks=shared_hit_blocks,
            shared_read_blocks=shared_read_blocks,
            peak_memory_bytes=peak_memory_bytes if peak_memory_bytes > 0 else None,
            fallback_triggered=False,
            timeout_ms=None,
            plan_json=root,
        )
