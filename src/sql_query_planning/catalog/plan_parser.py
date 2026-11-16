from __future__ import annotations
from typing import Any, Optional, Union
from sql_query_planning.catalog.models import (
    BaselinePlanTree,
    ExecutionPlanNode,
    JoinOperatorInfo,
    ScanMethodInfo,
)


class ExplainPlanParser:
    """Parses unhinted PostgreSQL EXPLAIN (COSTS, FORMAT JSON) execution plan trees."""

    JOIN_NODE_TYPES = {
        "Hash Join",
        "Nested Loop",
        "Merge Join",
    }

    SCAN_NODE_TYPES = {
        "Seq Scan",
        "Index Scan",
        "Index Only Scan",
        "Bitmap Heap Scan",
        "Bitmap Index Scan",
        "Tid Scan",
        "Subquery Scan",
        "Function Scan",
        "Values Scan",
        "CTE Scan",
        "WorkTable Scan",
        "Foreign Scan",
        "Custom Scan",
    }

    @classmethod
    def _parse_node(cls, raw: dict[str, Any]) -> ExecutionPlanNode:
        child_plans = [cls._parse_node(child) for child in raw.get("Plans", [])]

        return ExecutionPlanNode(
            node_type=raw.get("Node Type", "Unknown"),
            relation_name=raw.get("Relation Name"),
            schema_name=raw.get("Schema"),
            alias=raw.get("Alias"),
            index_name=raw.get("Index Name"),
            join_type=raw.get("Join Type"),
            startup_cost=float(raw.get("Startup Cost", 0.0)),
            total_cost=float(raw.get("Total Cost", 0.0)),
            plan_rows=float(raw.get("Plan Rows", 0.0)),
            plan_width=int(raw.get("Plan Width", 0)),
            filter_expr=raw.get("Filter"),
            hash_cond=raw.get("Hash Cond"),
            merge_cond=raw.get("Merge Cond"),
            join_filter=raw.get("Join Filter"),
            index_cond=raw.get("Index Cond"),
            plans=child_plans,
        )

    @classmethod
    def _extract_relations(cls, node: ExecutionPlanNode) -> list[str]:
        """Extracts list of relations/aliases appearing in a subtree."""
        rels = []
        rel_identifier = node.alias or node.relation_name
        if rel_identifier:
            rels.append(rel_identifier)
        for child in node.plans:
            rels.extend(cls._extract_relations(child))
        return rels

    @classmethod
    def _build_join_tree(cls, node: ExecutionPlanNode) -> str:
        """Constructs a nested join-tree expression, e.g. '((l o) c)' or 'c'."""
        if node.node_type in cls.JOIN_NODE_TYPES and len(node.plans) >= 2:
            left_expr = cls._build_join_tree(node.plans[0])
            right_expr = cls._build_join_tree(node.plans[1])
            if left_expr and right_expr:
                return f"({left_expr} {right_expr})"
            return left_expr or right_expr

        if node.plans:
            # For wrapper/intermediate nodes with children (e.g., Hash, Sort, Materialize, Aggregate)
            child_trees = [cls._build_join_tree(child) for child in node.plans]
            valid_trees = [t for t in child_trees if t]
            if len(valid_trees) == 1:
                return valid_trees[0]
            elif len(valid_trees) > 1:
                return f"({' '.join(valid_trees)})"

        # Leaf node
        return node.alias or node.relation_name or ""

    @classmethod
    def _collect_join_operators_and_scans(
        cls,
        node: ExecutionPlanNode,
        join_operators: list[JoinOperatorInfo],
        scan_methods: dict[str, ScanMethodInfo],
    ) -> None:
        if node.node_type in cls.JOIN_NODE_TYPES:
            outer_rels = cls._extract_relations(node.plans[0]) if len(node.plans) > 0 else []
            inner_rels = cls._extract_relations(node.plans[1]) if len(node.plans) > 1 else []
            outer_rel_str = outer_rels[0] if outer_rels else None
            inner_rel_str = inner_rels[0] if inner_rels else None

            condition = node.hash_cond or node.merge_cond or node.join_filter

            join_operators.append(
                JoinOperatorInfo(
                    operator=node.node_type,
                    join_type=node.join_type,
                    outer_relation=outer_rel_str,
                    inner_relation=inner_rel_str,
                    condition=condition,
                )
            )

        if node.node_type in cls.SCAN_NODE_TYPES or node.relation_name is not None:
            rel_key = node.alias or node.relation_name or "unknown"
            scan_methods[rel_key] = ScanMethodInfo(
                relation_name=node.relation_name or rel_key,
                alias=node.alias,
                scan_type=node.node_type,
                index_name=node.index_name,
                filter_expr=node.filter_expr,
                index_cond=node.index_cond,
                estimated_rows=node.plan_rows,
                startup_cost=node.startup_cost,
                total_cost=node.total_cost,
            )

        for child in node.plans:
            cls._collect_join_operators_and_scans(child, join_operators, scan_methods)

    @classmethod
    def parse(cls, payload: Union[list[dict[str, Any]], dict[str, Any]]) -> BaselinePlanTree:
        if isinstance(payload, list):
            if not payload:
                raise ValueError("Empty EXPLAIN payload provided")
            root_dict = payload[0]
        else:
            root_dict = payload

        plan_dict = root_dict.get("Plan", root_dict)
        root_node = cls._parse_node(plan_dict)

        join_operators: list[JoinOperatorInfo] = []
        scan_methods: dict[str, ScanMethodInfo] = {}

        cls._collect_join_operators_and_scans(root_node, join_operators, scan_methods)
        join_tree_expression = cls._build_join_tree(root_node)

        return BaselinePlanTree(
            root=root_node,
            startup_cost=root_node.startup_cost,
            total_cost=root_node.total_cost,
            plan_rows=root_node.plan_rows,
            join_tree_expression=join_tree_expression,
            join_operators=join_operators,
            scan_methods=scan_methods,
            raw_json=payload,
        )

    @classmethod
    def format_tree_ascii(cls, node: ExecutionPlanNode, indent: int = 0) -> str:
        """Formats an execution plan tree into an indented ASCII representation."""
        prefix = "  " * indent
        join_spec = f" ({node.join_type})" if node.join_type else ""
        rel_spec = ""
        if node.relation_name:
            if node.alias and node.alias != node.relation_name:
                rel_spec = f" on {node.relation_name} as {node.alias}"
            else:
                rel_spec = f" on {node.relation_name}"

        idx_spec = f" using {node.index_name}" if node.index_name else ""
        cost_spec = f" (cost={node.startup_cost:.2f}..{node.total_cost:.2f} rows={int(node.plan_rows)} width={node.plan_width})"

        lines = [f"{prefix}-> {node.node_type}{join_spec}{idx_spec}{rel_spec}{cost_spec}"]

        sub_prefix = "  " * (indent + 1)
        if node.hash_cond:
            lines.append(f"{sub_prefix}Hash Cond: {node.hash_cond}")
        if node.merge_cond:
            lines.append(f"{sub_prefix}Merge Cond: {node.merge_cond}")
        if node.join_filter:
            lines.append(f"{sub_prefix}Join Filter: {node.join_filter}")
        if node.index_cond:
            lines.append(f"{sub_prefix}Index Cond: {node.index_cond}")
        if node.filter_expr:
            lines.append(f"{sub_prefix}Filter: {node.filter_expr}")

        for child in node.plans:
            lines.append(cls.format_tree_ascii(child, indent + 1))

        return "\n".join(lines)
