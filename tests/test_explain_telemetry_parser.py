import pytest
from sql_query_planning.executor.models import ExecutionTelemetry
from sql_query_planning.executor.telemetry import ExplainTelemetryParser

def test_parse_explain_analyze_buffers_json():
    # Standard PostgreSQL EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) sample payload
    payload = [
        {
            "Plan": {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Startup Cost": 12.50,
                "Total Cost": 45.60,
                "Plan Rows": 100,
                "Plan Width": 64,
                "Actual Startup Time": 0.123,
                "Actual Total Time": 1.456,
                "Actual Rows": 95,
                "Actual Loops": 1,
                "Shared Hit Blocks": 10,
                "Shared Read Blocks": 5,
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "orders",
                        "Actual Startup Time": 0.010,
                        "Actual Total Time": 0.500,
                        "Actual Rows": 100,
                        "Actual Loops": 1,
                        "Shared Hit Blocks": 8,
                        "Shared Read Blocks": 2,
                    },
                    {
                        "Node Type": "Hash",
                        "Actual Startup Time": 0.050,
                        "Actual Total Time": 0.050,
                        "Actual Rows": 50,
                        "Actual Loops": 1,
                        "Peak Memory Usage": 32,  # in kB
                        "Plans": [
                            {
                                "Node Type": "Index Scan",
                                "Relation Name": "customers",
                                "Actual Startup Time": 0.020,
                                "Actual Total Time": 0.400,
                                "Actual Rows": 50,
                                "Actual Loops": 1,
                                "Shared Hit Blocks": 4,
                                "Shared Read Blocks": 1,
                            }
                        ],
                    },
                ],
            },
            "Planning Time": 0.450,
            "Triggers": [],
            "Execution Time": 1.950,
        }
    ]

    telemetry = ExplainTelemetryParser.parse(payload)

    assert isinstance(telemetry, ExecutionTelemetry)
    assert telemetry.planning_time_ms == 0.450
    assert telemetry.actual_total_time_ms == 1.950
    # Aggregated buffer blocks across all nodes:
    # Hash Join (10 hit, 5 read) + Seq Scan (8 hit, 2 read) + Index Scan (4 hit, 1 read) = 22 hit, 8 read
    assert telemetry.shared_hit_blocks == 22
    assert telemetry.shared_read_blocks == 8
    # 32 kB converted to bytes = 32 * 1024 = 32768 bytes
    assert telemetry.peak_memory_bytes == 32768
    assert telemetry.fallback_triggered is False
    assert telemetry.plan_json == payload[0]
