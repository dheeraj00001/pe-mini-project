import pytest
from sql_query_planning.catalog.plan_parser import ExplainPlanParser
from sql_query_planning.catalog.models import BaselinePlanTree, ExecutionPlanNode

def test_parse_single_table_seq_scan():
    raw_payload = [
        {
            "Plan": {
                "Node Type": "Seq Scan",
                "Relation Name": "customer",
                "Schema": "public",
                "Alias": "c",
                "Startup Cost": 0.0,
                "Total Cost": 45.20,
                "Plan Rows": 1200,
                "Plan Width": 36,
                "Filter": "(age > 21)",
            }
        }
    ]

    plan_tree = ExplainPlanParser.parse(raw_payload)

    assert isinstance(plan_tree, BaselinePlanTree)
    assert plan_tree.startup_cost == 0.0
    assert plan_tree.total_cost == 45.20
    assert plan_tree.plan_rows == 1200
    assert plan_tree.join_tree_expression == "c"
    assert len(plan_tree.join_operators) == 0
    assert "c" in plan_tree.scan_methods
    scan = plan_tree.scan_methods["c"]
    assert scan.scan_type == "Seq Scan"
    assert scan.relation_name == "customer"
    assert scan.alias == "c"
    assert scan.filter_expr == "(age > 21)"

def test_parse_two_table_hash_join():
    raw_payload = [
        {
            "Plan": {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Startup Cost": 15.50,
                "Total Cost": 98.75,
                "Plan Rows": 500,
                "Plan Width": 64,
                "Hash Cond": "(o.customer_id = c.id)",
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "orders",
                        "Alias": "o",
                        "Startup Cost": 0.0,
                        "Total Cost": 35.00,
                        "Plan Rows": 2000,
                        "Plan Width": 24,
                    },
                    {
                        "Node Type": "Hash",
                        "Startup Cost": 12.00,
                        "Total Cost": 12.00,
                        "Plan Rows": 500,
                        "Plan Width": 40,
                        "Plans": [
                            {
                                "Node Type": "Index Scan",
                                "Relation Name": "customers",
                                "Alias": "c",
                                "Index Name": "idx_cust_id",
                                "Startup Cost": 0.15,
                                "Total Cost": 12.00,
                                "Plan Rows": 500,
                                "Plan Width": 40,
                                "Index Cond": "(id > 100)",
                            }
                        ],
                    },
                ],
            }
        }
    ]

    plan_tree = ExplainPlanParser.parse(raw_payload)

    assert plan_tree.startup_cost == 15.50
    assert plan_tree.total_cost == 98.75
    assert plan_tree.plan_rows == 500
    assert plan_tree.join_tree_expression == "(o c)"
    assert len(plan_tree.join_operators) == 1
    join_op = plan_tree.join_operators[0]
    assert join_op.operator == "Hash Join"
    assert join_op.join_type == "Inner"
    assert join_op.outer_relation == "o"
    assert join_op.inner_relation == "c"
    assert join_op.condition == "(o.customer_id = c.id)"

    assert len(plan_tree.scan_methods) == 2
    assert plan_tree.scan_methods["o"].scan_type == "Seq Scan"
    assert plan_tree.scan_methods["c"].scan_type == "Index Scan"
    assert plan_tree.scan_methods["c"].index_name == "idx_cust_id"

def test_parse_multi_table_nested_joins():
    # 3-way join: (orders JOIN lineitem) JOIN customer
    raw_payload = {
        "Plan": {
            "Node Type": "Merge Join",
            "Join Type": "Inner",
            "Startup Cost": 50.0,
            "Total Cost": 250.0,
            "Plan Rows": 300,
            "Plan Width": 120,
            "Merge Cond": "(o.cust_id = c.cust_id)",
            "Plans": [
                {
                    "Node Type": "Hash Join",
                    "Join Type": "Inner",
                    "Startup Cost": 20.0,
                    "Total Cost": 150.0,
                    "Plan Rows": 600,
                    "Plan Width": 80,
                    "Hash Cond": "(l.order_id = o.order_id)",
                    "Plans": [
                        {
                            "Node Type": "Seq Scan",
                            "Relation Name": "lineitem",
                            "Alias": "l",
                            "Startup Cost": 0.0,
                            "Total Cost": 80.0,
                            "Plan Rows": 5000,
                            "Plan Width": 40,
                        },
                        {
                            "Node Type": "Hash",
                            "Startup Cost": 15.0,
                            "Total Cost": 15.0,
                            "Plan Rows": 1000,
                            "Plan Width": 40,
                            "Plans": [
                                {
                                    "Node Type": "Seq Scan",
                                    "Relation Name": "orders",
                                    "Alias": "o",
                                    "Startup Cost": 0.0,
                                    "Total Cost": 15.0,
                                    "Plan Rows": 1000,
                                    "Plan Width": 40,
                                }
                            ],
                        },
                    ],
                },
                {
                    "Node Type": "Index Scan",
                    "Relation Name": "customer",
                    "Alias": "c",
                    "Index Name": "customer_pkey",
                    "Startup Cost": 0.25,
                    "Total Cost": 30.0,
                    "Plan Rows": 500,
                    "Plan Width": 40,
                },
            ],
        }
    }

    plan_tree = ExplainPlanParser.parse(raw_payload)

    # outer is (l o), inner is c
    assert plan_tree.join_tree_expression == "((l o) c)"
    assert len(plan_tree.join_operators) == 2
    ops = [op.operator for op in plan_tree.join_operators]
    assert "Hash Join" in ops
    assert "Merge Join" in ops

    assert set(plan_tree.scan_methods.keys()) == {"l", "o", "c"}

def test_ascii_plan_tree_rendering():
    raw_payload = [
        {
            "Plan": {
                "Node Type": "Nested Loop",
                "Join Type": "Inner",
                "Startup Cost": 0.15,
                "Total Cost": 45.0,
                "Plan Rows": 10,
                "Plan Width": 32,
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "t1",
                        "Alias": "t1",
                        "Startup Cost": 0.0,
                        "Total Cost": 10.0,
                        "Plan Rows": 10,
                        "Plan Width": 16,
                    },
                    {
                        "Node Type": "Index Scan",
                        "Relation Name": "t2",
                        "Alias": "t2",
                        "Index Name": "idx_t2",
                        "Startup Cost": 0.15,
                        "Total Cost": 3.4,
                        "Plan Rows": 1,
                        "Plan Width": 16,
                        "Index Cond": "(id = t1.id)",
                    },
                ],
            }
        }
    ]

    plan_tree = ExplainPlanParser.parse(raw_payload)
    ascii_repr = ExplainPlanParser.format_tree_ascii(plan_tree.root)
    assert "Nested Loop (Inner)" in ascii_repr
    assert "Seq Scan on t1" in ascii_repr
    assert "Index Scan using idx_t2 on t2" in ascii_repr
    assert "Index Cond: (id = t1.id)" in ascii_repr
