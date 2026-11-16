import pytest
from sql_query_planning.catalog.models import (
    ColumnInfo,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.executor.models import ExecutionTelemetry
from sql_query_planning.optimizer.models import (
    ParsedHint,
    PhysicalPrompt,
    PhysicalPromptExemplar,
)
from sql_query_planning.optimizer.telemetry import DifferentialTelemetryCalculator
from sql_query_planning.optimizer.validator import PreExecutionHintValidator
from sql_query_planning.optimizer.verifier import PostExecutionPlanVerifier


@pytest.fixture
def complex_catalog():
    cust = TableSchema(
        name="customers",
        schema_name="public",
        columns={
            "c_id": ColumnInfo(name="c_id", data_type="integer", is_primary_key=True),
            "c_name": ColumnInfo(name="c_name", data_type="text"),
        },
        primary_keys=["c_id"],
        indexes=[IndexInfo(name="pk_customers", table_name="customers", columns=["c_id"])],
    )
    orders = TableSchema(
        name="orders",
        schema_name="public",
        columns={
            "o_id": ColumnInfo(name="o_id", data_type="integer", is_primary_key=True),
            "c_id": ColumnInfo(name="c_id", data_type="integer"),
            "o_date": ColumnInfo(name="o_date", data_type="date"),
        },
        primary_keys=["o_id"],
        indexes=[
            IndexInfo(name="pk_orders", table_name="orders", columns=["o_id"]),
            IndexInfo(name="idx_orders_cid", table_name="orders", columns=["c_id"]),
        ],
    )
    lineitem = TableSchema(
        name="lineitem",
        schema_name="public",
        columns={
            "l_id": ColumnInfo(name="l_id", data_type="integer", is_primary_key=True),
            "o_id": ColumnInfo(name="o_id", data_type="integer"),
            "qty": ColumnInfo(name="qty", data_type="integer"),
        },
        primary_keys=["l_id"],
        indexes=[
            IndexInfo(name="pk_lineitem", table_name="lineitem", columns=["l_id"]),
            IndexInfo(name="idx_lineitem_oid", table_name="lineitem", columns=["o_id"]),
        ],
    )
    return SchemaCatalog(
        schemas=["public"],
        tables={"customers": cust, "orders": orders, "lineitem": lineitem},
    )


def test_validator_with_multi_join_and_cte(complex_catalog):
    validator = PreExecutionHintValidator()
    sql = """
    WITH active_orders AS (
        SELECT o_id, c_id FROM orders WHERE o_date > '2026-01-01'
    )
    SELECT c.c_name, o.o_id, l.qty
    FROM customers c
    JOIN orders o ON c.c_id = o.c_id
    JOIN lineitem l ON o.o_id = l.o_id;
    """

    aliases = validator.extract_sql_aliases(sql)
    assert "c" in aliases
    assert "o" in aliases
    assert "l" in aliases

    hint = "/*+ Leading((c (o l))) HashJoin(c o) MergeJoin(o l) IndexScan(o idx_orders_cid) */"
    val_res = validator.validate(hint, sql, catalog=complex_catalog)
    assert val_res.is_valid is True
    assert len(val_res.parsed_hints) == 4


def test_validator_handles_negative_hints(complex_catalog):
    validator = PreExecutionHintValidator()
    sql = "SELECT c.c_name, o.o_id FROM customers c JOIN orders o ON c.c_id = o.c_id;"
    hint = "/*+ NoHashJoin(c o) NoSeqScan(o) IndexScan(o idx_orders_cid) */"

    val_res = validator.validate(hint, sql, catalog=complex_catalog)
    assert val_res.is_valid is True
    assert val_res.parsed_hints[0].is_negative is True
    assert val_res.parsed_hints[0].hint_type == "NoHashJoin"
    assert val_res.parsed_hints[1].is_negative is True
    assert val_res.parsed_hints[1].hint_type == "NoSeqScan"


def test_verifier_bitmap_index_scan():
    verifier = PostExecutionPlanVerifier()
    plan_json = {
        "Plan": {
            "Node Type": "Bitmap Heap Scan",
            "Relation Name": "orders",
            "Alias": "o",
            "Plans": [
                {
                    "Node Type": "Bitmap Index Scan",
                    "Index Name": "idx_orders_cid",
                }
            ],
        }
    }
    hints = [
        ParsedHint(
            hint_type="IndexScan",
            raw_text="IndexScan(o idx_orders_cid)",
            tables=["o"],
            indexes=["idx_orders_cid"],
        )
    ]
    status = verifier.verify(hints, plan_json)
    assert status.is_verified is True
    assert status.hint_ignored is False


def test_verifier_merge_join_and_index_only_scan():
    verifier = PostExecutionPlanVerifier()
    plan_json = {
        "Plan": {
            "Node Type": "Merge Join",
            "Join Type": "Inner",
            "Plans": [
                {
                    "Node Type": "Index Only Scan",
                    "Relation Name": "customers",
                    "Alias": "c",
                    "Index Name": "pk_customers",
                },
                {
                    "Node Type": "Index Scan",
                    "Relation Name": "orders",
                    "Alias": "o",
                    "Index Name": "idx_orders_cid",
                },
            ],
        }
    }

    hints = [
        ParsedHint(hint_type="MergeJoin", raw_text="MergeJoin(c o)", tables=["c", "o"]),
        ParsedHint(
            hint_type="IndexOnlyScan",
            raw_text="IndexOnlyScan(c pk_customers)",
            tables=["c"],
            indexes=["pk_customers"],
        ),
        ParsedHint(
            hint_type="IndexScan",
            raw_text="IndexScan(o idx_orders_cid)",
            tables=["o"],
            indexes=["idx_orders_cid"],
        ),
    ]

    status = verifier.verify(hints, plan_json)
    assert status.is_verified is True
    assert len(status.applied_hints) == 3
    assert len(status.ignored_hints) == 0


def test_differential_telemetry_without_plan_trees():
    calculator = DifferentialTelemetryCalculator()
    baseline = ExecutionTelemetry(
        actual_total_time_ms=25.0,
        shared_hit_blocks=10,
        shared_read_blocks=5,
        plan_json=None,
    )
    hinted = ExecutionTelemetry(
        actual_total_time_ms=5.0,
        shared_hit_blocks=8,
        shared_read_blocks=1,
        plan_json=None,
    )

    diff = calculator.compute(
        baseline_telemetry=baseline,
        hinted_telemetry=hinted,
        is_verified=True,
        fallback_triggered=False,
    )

    assert diff.speedup_ratio == 5.0
    assert diff.shared_hit_reduction == 2
    assert diff.shared_read_reduction == 4
    assert diff.join_tree_changed is False
