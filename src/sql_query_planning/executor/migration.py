import logging
import sqlite3
from pathlib import Path
from typing import Any, Optional, Union
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class MigrationReport(BaseModel):
    schema_name: str
    tables_migrated: list[str] = Field(default_factory=list)
    row_counts: dict[str, int] = Field(default_factory=dict)
    is_verified: bool = True
    errors: list[str] = Field(default_factory=list)

class SQLiteToPostgresMigrator:
    """Migrates SQLite benchmark databases (Spider / BIRD) to PostgreSQL schemas."""

    @staticmethod
    def map_sqlite_type_to_postgres(sqlite_type: str) -> str:
        """Maps SQLite column type affinities to PostgreSQL types."""
        t = sqlite_type.strip().upper()
        if not t:
            return "TEXT"
        if "BIGINT" in t or "INT8" in t:
            return "BIGINT"
        if "INT" in t:
            return "INTEGER"
        if "REAL" in t or "FLOA" in t or "DOUB" in t:
            return "DOUBLE PRECISION"
        if "NUMERIC" in t or "DECIMAL" in t:
            return "NUMERIC"
        if "BLOB" in t:
            return "BYTEA"
        if "DATE" in t or "TIME" in t:
            return "TIMESTAMP"
        if any(token in t for token in ("CHAR", "TEXT", "CLOB")):
            return "TEXT"
        return "TEXT"

    def migrate(
        self,
        sqlite_path: Union[str, Path],
        target_schema: str,
        pg_conn: Any,
    ) -> MigrationReport:
        """Migrates all tables and rows from a SQLite file into a PostgreSQL schema."""
        sqlite_file = Path(sqlite_path)
        if not sqlite_file.exists():
            raise FileNotFoundError(f"SQLite file not found: {sqlite_file}")

        sqlite_conn = sqlite3.connect(str(sqlite_file))
        sqlite_cur = sqlite_conn.cursor()

        tables_migrated: list[str] = []
        row_counts: dict[str, int] = []
        errors: list[str] = []
        row_counts_dict: dict[str, int] = {}
        is_verified = True

        try:
            with pg_conn.cursor() as pg_cur:
                # 1. Create designated schema
                pg_cur.execute(f"CREATE SCHEMA IF NOT EXISTS {target_schema};")

                # 2. Enumerate user tables from SQLite
                sqlite_cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
                )
                tables = [row[0] for row in sqlite_cur.fetchall()]

                for table_name in tables:
                    # Introspect columns
                    sqlite_cur.execute(f'PRAGMA table_info("{table_name}");')
                    cols_info = sqlite_cur.fetchall()
                    # cols_info: (cid, name, type, notnull, dflt_value, pk)

                    col_defs = []
                    col_names = []
                    pk_cols = []

                    for _, col_name, col_type, notnull, _, pk in cols_info:
                        col_names.append(col_name)
                        pg_type = self.map_sqlite_type_to_postgres(col_type)
                        col_def = f'"{col_name}" {pg_type}'
                        if pk > 0:
                            pk_cols.append(col_name)
                        elif notnull:
                            col_def += " NOT NULL"
                        col_defs.append(col_def)

                    if pk_cols:
                        pk_list = ", ".join(f'"{c}"' for c in pk_cols)
                        col_defs.append(f"PRIMARY KEY ({pk_list})")

                    create_table_ddl = (
                        f'CREATE TABLE IF NOT EXISTS {target_schema}."{table_name}" (\n  '
                        + ",\n  ".join(col_defs)
                        + "\n);"
                    )
                    pg_cur.execute(create_table_ddl)

                    # Migrate data
                    sqlite_cur.execute(f'SELECT * FROM "{table_name}";')
                    rows = sqlite_cur.fetchall()
                    src_count = len(rows)

                    if rows:
                        placeholders = ", ".join(["%s"] * len(col_names))
                        cols_joined = ", ".join(f'"{c}"' for c in col_names)
                        insert_sql = (
                            f'INSERT INTO {target_schema}."{table_name}" ({cols_joined}) VALUES ({placeholders});'
                        )
                        pg_cur.executemany(insert_sql, rows)

                    # Verify row counts
                    pg_cur.execute(f'SELECT COUNT(*) FROM {target_schema}."{table_name}";')
                    cnt_res = pg_cur.fetchone()
                    dst_count = cnt_res[0] if cnt_res else 0

                    if src_count != dst_count:
                        err_msg = (
                            f"Row count mismatch in table '{table_name}': "
                            f"SQLite has {src_count}, PostgreSQL has {dst_count}"
                        )
                        errors.append(err_msg)
                        is_verified = False

                    tables_migrated.append(table_name)
                    row_counts_dict[table_name] = src_count

            if hasattr(pg_conn, "commit"):
                pg_conn.commit()

        except Exception as e:
            logger.error("Migration failed: %s", e)
            errors.append(str(e))
            is_verified = False
            if hasattr(pg_conn, "rollback"):
                pg_conn.rollback()
        finally:
            sqlite_conn.close()

        return MigrationReport(
            schema_name=target_schema,
            tables_migrated=tables_migrated,
            row_counts=row_counts_dict,
            is_verified=is_verified,
            errors=errors,
        )
