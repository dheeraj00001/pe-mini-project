from __future__ import annotations
import csv
import io
import logging
import re
from typing import Any, Callable, Optional, Union
import psycopg
from sql_query_planning.catalog.models import (
    CheckConstraint,
    ColumnInfo,
    ColumnStats,
    ForeignKeyConstraint,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
    TableStats,
    UniqueConstraint,
)

logger = logging.getLogger(__name__)


def parse_pg_array(val: Optional[Union[str, list[Any]]]) -> Optional[list[str]]:
    """Parses a PostgreSQL array string (e.g. '{\"a\",\"b\"}' or '{1,2,3}') into a Python list of strings."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    if not isinstance(val, str):
        return [str(val)]
    s = val.strip()
    if not s:
        return []
    if not (s.startswith("{") and s.endswith("}")):
        return [s]
    content = s[1:-1].strip()
    if not content:
        return []
    try:
        reader = csv.reader(io.StringIO(content))
        for row in reader:
            return [item.strip() for item in row]
    except Exception as e:
        logger.debug("Failed parsing array string '%s': %s", s, e)
    return [item.strip().strip('"') for item in content.split(",")]


def parse_float_array(val: Optional[Union[str, list[Any]]]) -> Optional[list[float]]:
    """Parses a PostgreSQL array string into a list of floats."""
    items = parse_pg_array(val)
    if items is None:
        return None
    res: list[float] = []
    for item in items:
        try:
            res.append(float(item))
        except (ValueError, TypeError):
            pass
    return res


class CatalogReflector:
    """Reflects PostgreSQL system catalogs to extract schemas, constraints, indexes, and statistics."""

    SYSTEM_SCHEMAS = ("pg_catalog", "information_schema", "pg_toast")

    def __init__(
        self,
        connection: Optional[Any] = None,
        connection_factory: Optional[Union[Callable[[], Any], str]] = None,
    ):
        self._connection = connection
        self._connection_factory = connection_factory

    def _get_connection(self) -> Any:
        if self._connection is not None:
            return self._connection
        if callable(self._connection_factory):
            return self._connection_factory()
        if isinstance(self._connection_factory, str):
            return psycopg.connect(self._connection_factory)
        raise ValueError("No valid connection or connection_factory provided to CatalogReflector")

    def reflect_schema(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> SchemaCatalog:
        """Reflects table schemas, columns, constraints, indexes, and statistics."""
        conn = self._get_connection()
        tables: dict[str, TableSchema] = {}
        all_schemas = set(schemas or [])

        # 1. Reflect columns and tables
        col_query = """
        SELECT
            n.nspname AS schema_name,
            c.relname AS table_name,
            c.oid AS table_oid,
            a.attname AS column_name,
            pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
            a.attnotnull AS is_not_null,
            a.attnum AS column_index,
            pg_catalog.pg_get_expr(ad.adbin, ad.adrelid) AS default_value
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid
        LEFT JOIN pg_catalog.pg_attrdef ad ON (ad.adrelid = c.oid AND ad.adnum = a.attnum)
        WHERE c.relkind IN ('r', 'p', 'v', 'm')
          AND a.attnum > 0
          AND NOT a.attisdropped
          AND n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY n.nspname, c.relname, a.attnum;
        """

        with conn.cursor() as cur:
            cur.execute(col_query)
            col_rows = cur.fetchall()

        # Temporary mapping for attnum -> col_name: (schema, table, attnum) -> col_name
        attnum_to_col: dict[tuple[str, str, int], str] = {}

        for row in col_rows:
            s_name, t_name, t_oid, c_name, d_type, not_null, c_idx, dflt = (
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                bool(row[5]),
                int(row[6]),
                row[7],
            )
            if schemas and s_name not in schemas:
                continue
            if table_names and t_name not in table_names:
                continue

            all_schemas.add(s_name)
            qual_name = f"{s_name}.{t_name}"
            if qual_name not in tables:
                tables[qual_name] = TableSchema(name=t_name, schema_name=s_name)

            col_info = ColumnInfo(
                name=c_name,
                data_type=d_type,
                nullable=not not_null,
                default_value=dflt,
                column_index=c_idx,
            )
            tables[qual_name].columns[c_name] = col_info
            attnum_to_col[(s_name, t_name, c_idx)] = c_name

        # 2. Reflect constraints (PK, FK, CHECK, UNIQUE)
        con_query = """
        SELECT
            n.nspname AS schema_name,
            c.relname AS table_name,
            con.conname AS constraint_name,
            con.contype AS constraint_type,
            pg_catalog.pg_get_constraintdef(con.oid, true) AS constraint_definition,
            con.conkey AS column_indices,
            con.confkey AS foreign_column_indices,
            fn.nspname AS foreign_schema_name,
            fc.relname AS foreign_table_name
        FROM pg_catalog.pg_constraint con
        JOIN pg_catalog.pg_class c ON c.oid = con.conrelid
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        LEFT JOIN pg_catalog.pg_class fc ON fc.oid = con.confrelid
        LEFT JOIN pg_catalog.pg_namespace fn ON fn.oid = fc.relnamespace
        WHERE n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY n.nspname, c.relname, con.conname;
        """

        with conn.cursor() as cur:
            cur.execute(con_query)
            con_rows = cur.fetchall()

        for row in con_rows:
            (
                s_name,
                t_name,
                c_name,
                c_type,
                c_def,
                col_indices,
                fcol_indices,
                fs_name,
                ft_name,
            ) = row[0:9]

            qual_name = f"{s_name}.{t_name}"
            if qual_name not in tables:
                continue

            tbl = tables[qual_name]

            # Primary Key
            if c_type == "p":
                pk_cols = []
                if col_indices:
                    for idx in col_indices:
                        col = attnum_to_col.get((s_name, t_name, int(idx)))
                        if col:
                            pk_cols.append(col)
                if not pk_cols and c_def:
                    m = re.search(r"PRIMARY KEY\s*\((.*?)\)", c_def, re.IGNORECASE)
                    if m:
                        pk_cols = [c.strip().strip('"') for c in m.group(1).split(",")]

                for pk_col in pk_cols:
                    if pk_col in tbl.columns:
                        tbl.columns[pk_col].is_primary_key = True
                tbl.primary_keys = pk_cols

            # Foreign Key
            elif c_type == "f":
                constrained_cols = []
                if col_indices:
                    for idx in col_indices:
                        col = attnum_to_col.get((s_name, t_name, int(idx)))
                        if col:
                            constrained_cols.append(col)

                referenced_cols = []
                ref_s = fs_name or s_name
                ref_t = ft_name or ""
                if fcol_indices and ref_t:
                    for idx in fcol_indices:
                        col = attnum_to_col.get((ref_s, ref_t, int(idx)))
                        if col:
                            referenced_cols.append(col)

                if (not constrained_cols or not referenced_cols) and c_def:
                    m = re.search(
                        r"FOREIGN KEY\s*\((.*?)\)\s*REFERENCES\s*(?:(\w+)\.)?(\w+)\s*\((.*?)\)",
                        c_def,
                        re.IGNORECASE,
                    )
                    if m:
                        if not constrained_cols:
                            constrained_cols = [c.strip().strip('"') for c in m.group(1).split(",")]
                        if not ref_t:
                            ref_s = m.group(2) or s_name
                            ref_t = m.group(3)
                        if not referenced_cols:
                            referenced_cols = [c.strip().strip('"') for c in m.group(4).split(",")]

                tbl.foreign_keys.append(
                    ForeignKeyConstraint(
                        name=c_name,
                        constrained_table=t_name,
                        constrained_columns=constrained_cols,
                        referenced_schema=ref_s,
                        referenced_table=ref_t,
                        referenced_columns=referenced_cols,
                        definition=c_def,
                    )
                )

            # Check Constraint
            elif c_type == "c":
                chk_expr = c_def
                if c_def:
                    m = re.search(r"CHECK\s*\((.*)\)", c_def, re.IGNORECASE | re.DOTALL)
                    if m:
                        chk_expr = m.group(1).strip()
                tbl.check_constraints.append(
                    CheckConstraint(
                        name=c_name,
                        table_name=t_name,
                        expression=chk_expr or c_def or "",
                    )
                )

            # Unique Constraint
            elif c_type == "u":
                u_cols = []
                if col_indices:
                    for idx in col_indices:
                        col = attnum_to_col.get((s_name, t_name, int(idx)))
                        if col:
                            u_cols.append(col)
                if not u_cols and c_def:
                    m = re.search(r"UNIQUE\s*\((.*?)\)", c_def, re.IGNORECASE)
                    if m:
                        u_cols = [c.strip().strip('"') for c in m.group(1).split(",")]
                tbl.unique_constraints.append(
                    UniqueConstraint(
                        name=c_name,
                        table_name=t_name,
                        columns=u_cols,
                    )
                )

        # 3. Attach indexes and statistics
        indexes_by_table = self.reflect_indexes(schemas=schemas, table_names=table_names)
        for qname, idx_list in indexes_by_table.items():
            if qname in tables:
                tables[qname].indexes = idx_list

        stats_by_table = self.reflect_statistics(schemas=schemas, table_names=table_names)
        for qname, stat_obj in stats_by_table.items():
            if qname in tables:
                tables[qname].stats = stat_obj

        return SchemaCatalog(schemas=sorted(all_schemas), tables=tables)

    def reflect_indexes(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> dict[str, list[IndexInfo]]:
        """Queries pg_index, pg_class, and pg_am to extract complete physical index definitions."""
        conn = self._get_connection()
        idx_query = """
        SELECT
            n.nspname AS schema_name,
            c.relname AS table_name,
            ci.relname AS index_name,
            am.amname AS access_method,
            i.indisunique AS is_unique,
            i.indisprimary AS is_primary,
            pg_catalog.pg_get_indexdef(i.indexrelid) AS index_definition,
            i.indkey AS column_indices
        FROM pg_catalog.pg_index i
        JOIN pg_catalog.pg_class c ON c.oid = i.indrelid
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        JOIN pg_catalog.pg_class ci ON ci.oid = i.indexrelid
        JOIN pg_catalog.pg_am am ON am.oid = ci.relam
        WHERE n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY n.nspname, c.relname, ci.relname;
        """

        with conn.cursor() as cur:
            cur.execute(idx_query)
            rows = cur.fetchall()

        result: dict[str, list[IndexInfo]] = {}
        for row in rows:
            s_name, t_name, idx_name, am_name, is_uniq, is_pk, idx_def = row[0:7]
            if schemas and s_name not in schemas:
                continue
            if table_names and t_name not in table_names:
                continue

            # Extract columns from row[7] if given as column_names list, or parse idx_def
            col_names: list[str] = []
            if len(row) > 7 and isinstance(row[7], (list, tuple)):
                col_names = [str(x) for x in row[7]]
            elif idx_def:
                # e.g., CREATE INDEX idx ON schema.table USING btree (col1, col2)
                m = re.search(r"\(([^()]+)\)(?:\s+WHERE\s+.*)?$", idx_def)
                if m:
                    col_names = [c.strip().strip('"') for c in m.group(1).split(",")]

            qual_name = f"{s_name}.{t_name}"
            if qual_name not in result:
                result[qual_name] = []

            result[qual_name].append(
                IndexInfo(
                    name=idx_name,
                    table_name=t_name,
                    schema_name=s_name,
                    access_method=am_name,
                    is_unique=bool(is_uniq),
                    is_primary=bool(is_pk),
                    columns=col_names,
                    definition=idx_def,
                )
            )

        return result

    def reflect_statistics(
        self,
        schemas: Optional[list[str]] = None,
        table_names: Optional[list[str]] = None,
    ) -> dict[str, TableStats]:
        """Queries pg_class and pg_stats to retrieve table row counts and column distributions."""
        conn = self._get_connection()

        # Table-level stats (reltuples, relpages)
        tbl_query = """
        SELECT
            n.nspname AS schema_name,
            c.relname AS table_name,
            c.reltuples AS estimated_rows,
            c.relpages AS estimated_pages
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relkind IN ('r', 'p', 'm')
          AND n.nspname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY n.nspname, c.relname;
        """

        result: dict[str, TableStats] = {}
        with conn.cursor() as cur:
            cur.execute(tbl_query)
            tbl_rows = cur.fetchall()

        for row in tbl_rows:
            s_name, t_name, est_rows, est_pages = row[0], row[1], float(row[2] or 0.0), int(row[3] or 0)
            if schemas and s_name not in schemas:
                continue
            if table_names and t_name not in table_names:
                continue

            qual_name = f"{s_name}.{t_name}"
            result[qual_name] = TableStats(
                table_name=t_name,
                schema_name=s_name,
                estimated_rows=est_rows,
                estimated_pages=est_pages,
            )

        # Column-level stats (n_distinct, null_frac, correlation, most_common_vals, histogram_bounds)
        col_query = """
        SELECT
            s.schemaname AS schema_name,
            s.tablename AS table_name,
            s.attname AS column_name,
            s.null_frac,
            s.avg_width,
            s.n_distinct,
            s.correlation,
            s.most_common_vals::text AS most_common_vals,
            s.most_common_freqs::text AS most_common_freqs,
            s.histogram_bounds::text AS histogram_bounds
        FROM pg_catalog.pg_stats s
        WHERE s.schemaname NOT IN ('pg_catalog', 'information_schema', 'pg_toast')
        ORDER BY s.schemaname, s.tablename, s.attname;
        """

        with conn.cursor() as cur:
            cur.execute(col_query)
            col_rows = cur.fetchall()

        for row in col_rows:
            (
                s_name,
                t_name,
                c_name,
                null_frac,
                avg_width,
                n_distinct,
                correlation,
                mcv_raw,
                mcf_raw,
                hist_raw,
            ) = row[0:10]

            if schemas and s_name not in schemas:
                continue
            if table_names and t_name not in table_names:
                continue

            qual_name = f"{s_name}.{t_name}"
            if qual_name not in result:
                result[qual_name] = TableStats(
                    table_name=t_name,
                    schema_name=s_name,
                )

            col_stats = ColumnStats(
                column_name=c_name,
                null_frac=float(null_frac or 0.0),
                avg_width=int(avg_width) if avg_width is not None else None,
                n_distinct=float(n_distinct or 0.0),
                correlation=float(correlation) if correlation is not None else None,
                most_common_vals=parse_pg_array(mcv_raw),
                most_common_freqs=parse_float_array(mcf_raw),
                histogram_bounds=parse_pg_array(hist_raw),
            )
            result[qual_name].column_stats[c_name] = col_stats

        return result
