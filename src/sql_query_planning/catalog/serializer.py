from __future__ import annotations
import json
import logging
import re
from typing import Any, Callable, Optional, Union
import psycopg
from sql_query_planning.catalog.models import (
    BaselinePlanTree,
    GroundingContext,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.catalog.plan_parser import ExplainPlanParser
from sql_query_planning.catalog.reflection import CatalogReflector

logger = logging.getLogger(__name__)


class CatalogContextSerializer:
    """Serializes PostgreSQL catalog state and baseline execution plans into deterministic prompt context."""

    def __init__(
        self,
        catalog: Optional[SchemaCatalog] = None,
        connection: Optional[Any] = None,
        connection_factory: Optional[Union[Callable[[], Any], str]] = None,
        executor: Optional[Any] = None,
        default_schemas: Optional[list[str]] = None,
    ):
        self._catalog = catalog
        self._connection = connection
        self._connection_factory = connection_factory
        self._executor = executor
        self.default_schemas = default_schemas or ["public"]

    def _get_connection(self) -> Any:
        if self._connection is not None:
            return self._connection
        if self._executor is not None and hasattr(self._executor, "_get_connection"):
            return self._executor._get_connection()
        if callable(self._connection_factory):
            return self._connection_factory()
        if isinstance(self._connection_factory, str):
            return psycopg.connect(self._connection_factory)
        raise ValueError("No database connection or connection_factory available")

    def reflect(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
        refresh: bool = False,
    ) -> SchemaCatalog:
        """Retrieves or refreshes the SchemaCatalog via CatalogReflector."""
        if self._catalog is not None and not refresh:
            return self._catalog

        target_schemas = schemas or self.default_schemas
        reflector = CatalogReflector(
            connection=self._connection,
            connection_factory=self._connection_factory or (self._executor._get_connection if self._executor else None),
        )
        self._catalog = reflector.reflect_schema(schemas=target_schemas, table_names=table_names)
        return self._catalog

    def extract_table_names_from_sql(self, sql: str) -> list[str]:
        """Extracts table names referenced in a SQL query, grounded in the active catalog if available."""
        found_tables: set[str] = set()

        # If catalog is available, match against catalog table names
        if self._catalog and self._catalog.tables:
            for tbl in self._catalog.tables.values():
                pattern = rf"\b{re.escape(tbl.name)}\b"
                if re.search(pattern, sql, re.IGNORECASE):
                    found_tables.add(tbl.name)

        if not found_tables:
            # Fallback regex search for FROM and JOIN clauses
            matches = re.findall(
                r"\b(?:FROM|JOIN)\s+(?:([a-zA-Z0-9_]+)\.)?([a-zA-Z0-9_]+)",
                sql,
                re.IGNORECASE,
            )
            for schema_part, table_part in matches:
                if table_part.upper() not in ("SELECT", "LATERAL", "UNNEST"):
                    found_tables.add(table_part)

        return sorted(found_tables)

    def extract_baseline_plan(self, sql: str) -> BaselinePlanTree:
        """Executes unhinted EXPLAIN (COSTS, FORMAT JSON) <sql> and parses the plan tree."""
        explain_sql = f"EXPLAIN (COSTS, FORMAT JSON) {sql.strip()}"
        conn = self._get_connection()

        try:
            with conn.cursor() as cur:
                # Execute in read-only transaction
                try:
                    cur.execute("SET TRANSACTION READ ONLY;")
                except Exception:
                    pass
                cur.execute(explain_sql)
                row = cur.fetchone()
                if not row:
                    raise RuntimeError("Failed to obtain EXPLAIN output from PostgreSQL")
                raw_payload = row[0]
                if isinstance(raw_payload, str):
                    raw_payload = json.loads(raw_payload)
                return ExplainPlanParser.parse(raw_payload)
        finally:
            try:
                conn.rollback()
            except Exception as e:
                logger.debug("Rollback after explain plan: %s", e)

    def _get_active_tables(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> list[TableSchema]:
        """Returns sorted list of TableSchema objects matching schema/table filters."""
        cat = self.reflect(schemas=schemas, table_names=table_names)
        target_schemas = set(schemas or cat.schemas or self.default_schemas)

        active = []
        for tbl in cat.tables.values():
            if target_schemas and tbl.schema_name not in target_schemas:
                continue
            if table_names and tbl.name not in table_names:
                continue
            active.append(tbl)

        # Deterministic sort by schema_name, table_name
        return sorted(active, key=lambda t: (t.schema_name, t.name))

    def serialize_schema_section(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> str:
        """Serializes tables, columns, primary keys, and foreign keys into clean Markdown."""
        tables = self._get_active_tables(schemas=schemas, table_names=table_names)
        lines = ["### Schema & Constraints"]

        for tbl in tables:
            lines.append(f"Table: {tbl.schema_name}.{tbl.name}")
            lines.append("Columns:")
            # Sort columns by column_index
            sorted_cols = sorted(tbl.columns.values(), key=lambda c: (c.column_index, c.name))
            for col in sorted_cols:
                pk_badge = " [PRIMARY KEY]" if col.is_primary_key else ""
                not_null_badge = " [NOT NULL]" if not col.nullable else ""
                default_badge = f" [DEFAULT {col.default_value}]" if col.default_value else ""
                lines.append(f"  - {col.name}: {col.data_type}{pk_badge}{not_null_badge}{default_badge}")

            if tbl.primary_keys:
                pk_str = ", ".join(tbl.primary_keys)
                lines.append(f"Primary Key: ({pk_str})")

            if tbl.foreign_keys:
                lines.append("Foreign Keys:")
                for fk in sorted(tbl.foreign_keys, key=lambda f: f.name):
                    c_cols = ", ".join(fk.constrained_columns)
                    r_cols = ", ".join(fk.referenced_columns)
                    lines.append(f"  - ({c_cols}) -> {fk.referenced_table}({r_cols})")

            if tbl.check_constraints:
                lines.append("Check Constraints:")
                for chk in sorted(tbl.check_constraints, key=lambda c: c.name):
                    lines.append(f"  - {chk.name}: {chk.expression}")

            lines.append("")

        return "\n".join(lines).strip()

    def serialize_indexes_section(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> str:
        """Serializes pre-existing physical database indexes into clean Markdown."""
        tables = self._get_active_tables(schemas=schemas, table_names=table_names)
        lines = ["### Available Indexes"]

        has_indexes = False
        for tbl in tables:
            if not tbl.indexes:
                continue
            has_indexes = True
            lines.append(f"Table: {tbl.schema_name}.{tbl.name}")
            for idx in sorted(tbl.indexes, key=lambda i: i.name):
                uniq_badge = " [UNIQUE]" if idx.is_unique else ""
                pk_badge = " [PRIMARY KEY]" if idx.is_primary else ""
                cols_str = ", ".join(idx.columns)
                lines.append(
                    f"  - {idx.name} ({idx.access_method}, columns: [{cols_str}]){uniq_badge}{pk_badge}"
                )
            lines.append("")

        if not has_indexes:
            lines.append("No user indexes defined.")

        return "\n".join(lines).strip()

    def serialize_statistics_section(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> str:
        """Serializes table row counts, page counts, and column distribution statistics into clean Markdown."""
        tables = self._get_active_tables(schemas=schemas, table_names=table_names)
        lines = ["### Catalog Statistics"]

        has_stats = False
        for tbl in tables:
            st = tbl.stats
            if st is None and not tbl.columns:
                continue
            has_stats = True
            est_rows = int(st.estimated_rows) if st else 0
            est_pages = st.estimated_pages if st else 0
            lines.append(
                f"Table: {tbl.schema_name}.{tbl.name} (estimated_rows: {est_rows}, estimated_pages: {est_pages})"
            )

            if st and st.column_stats:
                lines.append("Columns:")
                for c_name in sorted(st.column_stats.keys()):
                    cs = st.column_stats[c_name]
                    parts = [
                        f"null_frac={cs.null_frac:.2f}",
                        f"n_distinct={int(cs.n_distinct) if cs.n_distinct.is_integer() else cs.n_distinct:.1f}",
                    ]
                    if cs.correlation is not None:
                        parts.append(f"correlation={cs.correlation:.2f}")
                    if cs.most_common_vals:
                        mcv_preview = cs.most_common_vals[:5]
                        parts.append(f"most_common_vals={mcv_preview}")
                    if cs.histogram_bounds:
                        hist_preview = [cs.histogram_bounds[0], cs.histogram_bounds[-1]]
                        parts.append(f"histogram_bounds_min_max={hist_preview}")

                    lines.append(f"  - {c_name}: {', '.join(parts)}")

            lines.append("")

        if not has_stats:
            lines.append("No statistics available.")

        return "\n".join(lines).strip()

    def serialize_baseline_plan_section(self, plan_tree: BaselinePlanTree) -> str:
        """Serializes a BaselinePlanTree into clean, informative Markdown."""
        lines = ["### Baseline Execution Plan"]
        lines.append(
            f"Total Cost: {plan_tree.total_cost:.2f} | "
            f"Startup Cost: {plan_tree.startup_cost:.2f} | "
            f"Estimated Rows: {int(plan_tree.plan_rows)}"
        )
        if plan_tree.join_tree_expression:
            lines.append(f"Default Join Tree: {plan_tree.join_tree_expression}")

        if plan_tree.join_operators:
            lines.append("Join Operators:")
            for op in plan_tree.join_operators:
                cond_str = f" ON {op.condition}" if op.condition else ""
                lines.append(
                    f"  - {op.operator} ({op.join_type or 'Inner'}): {op.outer_relation} JOIN {op.inner_relation}{cond_str}"
                )

        if plan_tree.scan_methods:
            lines.append("Scan Methods:")
            for alias in sorted(plan_tree.scan_methods.keys()):
                scan = plan_tree.scan_methods[alias]
                idx_spec = f" using {scan.index_name}" if scan.index_name else ""
                lines.append(
                    f"  - {alias}: {scan.scan_type}{idx_spec} "
                    f"(estimated rows: {int(scan.estimated_rows)}, cost: {scan.startup_cost:.2f}..{scan.total_cost:.2f})"
                )

        lines.append("Plan Tree Structure:")
        ascii_tree = ExplainPlanParser.format_tree_ascii(plan_tree.root)
        for tree_line in ascii_tree.split("\n"):
            lines.append(f"  {tree_line}")

        return "\n".join(lines).strip()

    def serialize_semantic_context(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> str:
        """Formats schema definitions, types, nullability, and PK/FKs for Stage 1 Semantic SQL Generator."""
        return self.serialize_schema_section(schemas=schemas, table_names=table_names)

    def serialize_physical_context(
        self,
        sql: str,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> str:
        """Formats schema, pre-existing indexes, statistics, and baseline EXPLAIN plan for Stage 2 Physical Plan Optimizer."""
        # Selective extraction of tables if not explicitly specified
        active_tables = table_names or self.extract_table_names_from_sql(sql)

        schema_sec = self.serialize_schema_section(schemas=schemas, table_names=active_tables)
        indexes_sec = self.serialize_indexes_section(schemas=schemas, table_names=active_tables)
        stats_sec = self.serialize_statistics_section(schemas=schemas, table_names=active_tables)

        plan_tree = self.extract_baseline_plan(sql)
        plan_sec = self.serialize_baseline_plan_section(plan_tree)

        sections = [schema_sec, indexes_sec, stats_sec, plan_sec]
        return "\n\n".join(s for s in sections if s)

    def serialize_grounding_context(
        self,
        sql: Optional[str] = None,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> GroundingContext:
        """Constructs a structured GroundingContext model containing individual sections and full prompt context."""
        active_tables = table_names
        if active_tables is None and sql is not None:
            active_tables = self.extract_table_names_from_sql(sql)

        schema_sec = self.serialize_schema_section(schemas=schemas, table_names=active_tables)
        indexes_sec = self.serialize_indexes_section(schemas=schemas, table_names=active_tables)
        stats_sec = self.serialize_statistics_section(schemas=schemas, table_names=active_tables)

        plan_sec = None
        if sql:
            plan_tree = self.extract_baseline_plan(sql)
            plan_sec = self.serialize_baseline_plan_section(plan_tree)

        sections = [schema_sec, indexes_sec, stats_sec]
        if plan_sec:
            sections.append(plan_sec)

        full_prompt = "\n\n".join(s for s in sections if s)

        return GroundingContext(
            schema_context=schema_sec,
            indexes_context=indexes_sec,
            statistics_context=stats_sec,
            baseline_plan_context=plan_sec,
            full_prompt_context=full_prompt,
        )
