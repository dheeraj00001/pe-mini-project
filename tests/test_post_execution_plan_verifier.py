import pytest
from sql_query_planning.optimizer.models import ParsedHint
from sql_query_planning.optimizer.verifier import PostExecutionPlanVerifier


@pytest.fixture
def plan_json_hash_join_with_index_scan():
    """EXPLAIN JSON payload with Hash Join, Index Scan on e, Seq Scan on d."""
    return [
        {
            "Plan": {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Hash Cond": "(e.dept_id = d.dept_id)",
                "Plans": [
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "employees",
                        "Alias": "e",
                        "Index Name": "idx_emp_dept",
                        "Actual Total Time": 1.25,
                    },
                    {
                        "Node Type": "Hash",
                        "Plans": [
                            {
                                "Node Type": "Seq Scan",
                                "Relation Name": "departments",
                                "Alias": "d",
                                "Actual Total Time": 0.45,
                            }
                        ],
                    },
                ],
            },
            "Planning Time": 0.32,
            "Execution Time": 1.95,
        }
    ]


@pytest.fixture
def plan_json_nested_loop_seq_scan():
    """EXPLAIN JSON payload with Nested Loop and Seq Scan on both tables."""
    return [
        {
            "Plan": {
                "Node Type": "Nested Loop",
                "Join Type": "Inner",
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "departments",
                        "Alias": "d",
                        "Actual Total Time": 0.50,
                    },
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "employees",
                        "Alias": "e",
                        "Actual Total Time": 12.30,
                    },
                ],
            },
            "Planning Time": 0.25,
            "Execution Time": 13.10,
        }
    ]


def test_verifier_certifies_matching_plan(plan_json_hash_join_with_index_scan):
    verifier = PostExecutionPlanVerifier()
    hints = [
        ParsedHint(hint_type="HashJoin", raw_text="HashJoin(e d)", tables=["e", "d"]),
        ParsedHint(
            hint_type="IndexScan",
            raw_text="IndexScan(e idx_emp_dept)",
            tables=["e"],
            indexes=["idx_emp_dept"],
        ),
        ParsedHint(hint_type="SeqScan", raw_text="SeqScan(d)", tables=["d"]),
    ]

    status = verifier.verify(hints, plan_json_hash_join_with_index_scan)
    assert status.is_verified is True
    assert status.hint_ignored is False
    assert len(status.applied_hints) == 3
    assert len(status.ignored_hints) == 0


def test_verifier_detects_ignored_join_operator(plan_json_nested_loop_seq_scan):
    verifier = PostExecutionPlanVerifier()
    # User requested HashJoin, but plan executed Nested Loop
    hints = [
        ParsedHint(hint_type="HashJoin", raw_text="HashJoin(e d)", tables=["e", "d"]),
    ]

    status = verifier.verify(hints, plan_json_nested_loop_seq_scan)
    assert status.is_verified is False
    assert status.hint_ignored is True
    assert len(status.ignored_hints) == 1
    assert status.ignored_hints[0].hint_type == "HashJoin"
    assert any("Nested Loop" in diag for diag in status.diagnostics)


def test_verifier_detects_ignored_index_scan(plan_json_nested_loop_seq_scan):
    verifier = PostExecutionPlanVerifier()
    # User requested IndexScan on e, but plan executed Seq Scan
    hints = [
        ParsedHint(
            hint_type="IndexScan",
            raw_text="IndexScan(e idx_emp_dept)",
            tables=["e"],
            indexes=["idx_emp_dept"],
        )
    ]

    status = verifier.verify(hints, plan_json_nested_loop_seq_scan)
    assert status.is_verified is False
    assert status.hint_ignored is True
    assert len(status.ignored_hints) == 1
    assert status.ignored_hints[0].hint_type == "IndexScan"
    assert any("Seq Scan" in diag for diag in status.diagnostics)


def test_verifier_detects_dbms_warning_telemetry(plan_json_hash_join_with_index_scan):
    verifier = PostExecutionPlanVerifier()
    hints = [
        ParsedHint(hint_type="HashJoin", raw_text="HashJoin(e d)", tables=["e", "d"]),
    ]
    notices = [
        "WARNING: pg_hint_plan: hint 'HashJoin(e d)' ignored due to optimizer constraints"
    ]

    status = verifier.verify(hints, plan_json_hash_join_with_index_scan, notices=notices)
    assert status.is_verified is False
    assert status.hint_ignored is True
    assert any("pg_hint_plan" in diag for diag in status.diagnostics)
