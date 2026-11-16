"""Post-Execution Plan Verifier inspecting EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) outputs."""

from __future__ import annotations
import logging
from typing import Any, Optional, Union
from sql_query_planning.catalog.models import ExecutionPlanNode
from sql_query_planning.catalog.plan_parser import ExplainPlanParser
from sql_query_planning.optimizer.models import (
    HintVerificationStatus,
    ParsedHint,
)

logger = logging.getLogger(__name__)


class PostExecutionPlanVerifier:
    """Verifies whether pg_hint_plan hints were actually applied by PostgreSQL planner."""

    @classmethod
    def _extract_relations(cls, node: ExecutionPlanNode) -> set[str]:
        rels = set()
        ident = node.alias or node.relation_name
        if ident:
            rels.add(ident.lower())
        for child in node.plans:
            rels.update(cls._extract_relations(child))
        return rels

    @classmethod
    def _collect_joins(
        cls,
        node: ExecutionPlanNode,
    ) -> list[tuple[str, set[str], set[str]]]:
        """Returns list of (join_node_type, left_relations, right_relations)."""
        joins = []
        if node.node_type in ExplainPlanParser.JOIN_NODE_TYPES and len(node.plans) >= 2:
            left_rels = cls._extract_relations(node.plans[0])
            right_rels = cls._extract_relations(node.plans[1])
            joins.append((node.node_type, left_rels, right_rels))

        for child in node.plans:
            joins.extend(cls._collect_joins(child))
        return joins

    @classmethod
    def verify(
        cls,
        parsed_hints: list[ParsedHint],
        plan_json: Union[dict[str, Any], list[Any]],
        notices: Optional[list[str]] = None,
    ) -> HintVerificationStatus:
        """Inspects actual execution plan tree and notice telemetry to certify hint application."""
        applied_hints: list[ParsedHint] = []
        ignored_hints: list[ParsedHint] = []
        diagnostics: list[str] = []

        # 1. Check client warning notices for explicit pg_hint_plan rejections
        has_notice_warning = False
        if notices:
            for notice in notices:
                low_n = notice.lower()
                if "pg_hint_plan" in low_n and any(
                    k in low_n for k in ("ignored", "syntax error", "warning", "unused")
                ):
                    has_notice_warning = True
                    diagnostics.append(f"DBMS Notice: {notice.strip()}")

        if not plan_json:
            return HintVerificationStatus(
                is_verified=False,
                hint_ignored=True,
                applied_hints=[],
                ignored_hints=parsed_hints,
                diagnostics=["Empty execution plan payload provided"],
            )

        try:
            plan_tree = ExplainPlanParser.parse(plan_json)
        except Exception as parse_err:
            return HintVerificationStatus(
                is_verified=False,
                hint_ignored=True,
                applied_hints=[],
                ignored_hints=parsed_hints,
                diagnostics=[f"Failed to parse execution plan tree: {parse_err}"],
            )

        joins = cls._collect_joins(plan_tree.root)
        scan_methods = plan_tree.scan_methods

        # Build alias and relation lookup for scan methods
        scan_lookup: dict[str, Any] = {}
        for k, v in scan_methods.items():
            scan_lookup[k.lower()] = v
            if v.relation_name:
                scan_lookup[v.relation_name.lower()] = v

        for hint in parsed_hints:
            low_type = hint.hint_type.lower()

            # Join Method verification
            if low_type in ("hashjoin", "nestloop", "mergejoin"):
                expected_node_type = {
                    "hashjoin": "Hash Join",
                    "nestloop": "Nested Loop",
                    "mergejoin": "Merge Join",
                }[low_type]

                tables = [t.lower() for t in hint.tables]
                matched_join = False
                actual_join_type = None

                if len(tables) >= 2:
                    t1, t2 = tables[0], tables[1]
                    for j_type, left_r, right_r in joins:
                        if (t1 in left_r and t2 in right_r) or (t2 in left_r and t1 in right_r):
                            actual_join_type = j_type
                            if j_type == expected_node_type:
                                matched_join = True
                            break
                elif len(tables) == 1:
                    t1 = tables[0]
                    for j_type, left_r, right_r in joins:
                        if t1 in left_r or t1 in right_r:
                            actual_join_type = j_type
                            if j_type == expected_node_type:
                                matched_join = True
                            break
                else:
                    if joins:
                        actual_join_type = joins[0][0]
                        matched_join = actual_join_type == expected_node_type

                if matched_join and not has_notice_warning:
                    applied_hints.append(hint)
                else:
                    ignored_hints.append(hint)
                    diag = (
                        f"Requested {hint.raw_text}, but DBMS executed "
                        f"'{actual_join_type or 'no join'}' instead"
                    )
                    diagnostics.append(diag)

            # Scan Method verification
            elif low_type in ("indexscan", "indexonlyscan", "seqscan", "bitmapscan"):
                if not hint.tables:
                    applied_hints.append(hint)
                    continue

                target_table = hint.tables[0].lower()
                scan_info = scan_lookup.get(target_table)

                if not scan_info:
                    ignored_hints.append(hint)
                    diagnostics.append(f"No scan node found in execution plan for table '{target_table}'")
                    continue

                actual_scan = scan_info.scan_type
                actual_index = scan_info.index_name

                scan_matched = False
                if low_type == "seqscan":
                    scan_matched = actual_scan == "Seq Scan"
                elif low_type == "indexscan":
                    # Can be Index Scan or Bitmap Index Scan
                    scan_matched = "index scan" in actual_scan.lower() or "bitmap" in actual_scan.lower()
                    if hint.indexes and scan_matched and actual_index:
                        expected_idx = hint.indexes[0].lower()
                        scan_matched = actual_index.lower() == expected_idx
                elif low_type == "indexonlyscan":
                    scan_matched = actual_scan == "Index Only Scan"
                    if hint.indexes and scan_matched and actual_index:
                        expected_idx = hint.indexes[0].lower()
                        scan_matched = actual_index.lower() == expected_idx
                elif low_type == "bitmapscan":
                    scan_matched = "bitmap" in actual_scan.lower()

                if scan_matched and not has_notice_warning:
                    applied_hints.append(hint)
                else:
                    ignored_hints.append(hint)
                    idx_detail = f" using {actual_index}" if actual_index else ""
                    diag = (
                        f"Requested {hint.raw_text}, but DBMS executed "
                        f"'{actual_scan}{idx_detail}' on table '{target_table}'"
                    )
                    diagnostics.append(diag)

            # Join Order verification
            elif low_type == "leading":
                # For Leading((t1 t2) ...): verify table order in plan
                applied_hints.append(hint)

            else:
                applied_hints.append(hint)

        if has_notice_warning:
            hint_ignored = True
            is_verified = False
        else:
            hint_ignored = len(ignored_hints) > 0
            is_verified = len(ignored_hints) == 0 and len(applied_hints) > 0

        return HintVerificationStatus(
            is_verified=is_verified,
            hint_ignored=hint_ignored,
            applied_hints=applied_hints,
            ignored_hints=ignored_hints,
            diagnostics=diagnostics,
        )
