import json
import logging
from typing import Any, Callable, Optional, Union
import psycopg
from sql_query_planning.executor.models import (
    BaselineProfile,
    ExecutionTelemetry,
    QueryResult,
)
from sql_query_planning.executor.telemetry import ExplainTelemetryParser

logger = logging.getLogger(__name__)

class DatabaseExecutor:
    """Sandboxed database execution engine with transaction isolation and timeout guards."""

    def __init__(
        self,
        connection_factory: Union[Callable[[], Any], str],
        max_timeout_ms: float = 30000.0,
    ):
        self.connection_factory = connection_factory
        self.max_timeout_ms = max_timeout_ms

    @staticmethod
    def compute_adaptive_timeout(default_time_ms: float, max_timeout_ms: float) -> float:
        """Computes T_timeout = min(1.2 * T_default, MAX_TIMEOUT)."""
        return min(1.2 * default_time_ms, max_timeout_ms)

    def _get_connection(self) -> Any:
        if callable(self.connection_factory):
            return self.connection_factory()
        elif isinstance(self.connection_factory, str):
            return psycopg.connect(self.connection_factory)
        raise ValueError("Invalid connection factory provided")

    def profile_baseline(self, sql: str) -> BaselineProfile:
        """Executes unhinted query with EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) to capture baseline performance."""
        target_sql = f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql.strip()}"
        conn = self._get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY;")
                cur.execute(target_sql)
                row = cur.fetchone()
                if not row:
                    raise RuntimeError("Failed to obtain EXPLAIN output from PostgreSQL")
                raw_payload = row[0]
                if isinstance(raw_payload, str):
                    raw_payload = json.loads(raw_payload)
                telemetry = ExplainTelemetryParser.parse(raw_payload)
                return BaselineProfile(
                    sql=sql,
                    execution_time_ms=telemetry.actual_total_time_ms,
                    planning_time_ms=telemetry.planning_time_ms,
                    telemetry=telemetry,
                )
        finally:
            try:
                conn.rollback()
            except Exception as rb_err:
                logger.error("Failed to rollback baseline transaction: %s", rb_err)

    def _execute_raw(
        self,
        conn: Any,
        sql: str,
        timeout_ms: Optional[float] = None,
    ) -> tuple[list[str], list[tuple[Any, ...]]]:
        """Executes a single statement inside a read-only transaction with mandatory rollback."""
        columns: list[str] = []
        rows: list[tuple[Any, ...]] = []
        try:
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY;")
                if timeout_ms is not None:
                    timeout_val = max(1, int(round(timeout_ms)))
                    cur.execute(f"SET LOCAL statement_timeout = {timeout_val};")

                cur.execute(sql)
                if cur.description:
                    columns = [
                        col.name if hasattr(col, "name") and isinstance(col.name, str) else str(col[0])
                        for col in cur.description
                    ]
                    rows = cur.fetchall()
            return columns, rows
        finally:
            try:
                conn.rollback()
            except Exception as rb_err:
                logger.error("Failed to rollback transaction: %s", rb_err)

    def execute(
        self,
        sql: str,
        hint: Optional[str] = None,
        baseline_profile: Optional[BaselineProfile] = None,
    ) -> QueryResult:
        """Executes a SQL query in a sandboxed, read-only transaction with mandatory rollback and automatic baseline fallback."""
        unhinted_sql = sql.strip()
        conn = self._get_connection()

        if hint:
            hint_str = hint.strip()
            if not hint_str.startswith("/*+"):
                hint_str = f"/*+ {hint_str} */"
            target_sql = f"{hint_str} {unhinted_sql}"

            timeout_ms = (
                self.compute_adaptive_timeout(
                    baseline_profile.execution_time_ms, self.max_timeout_ms
                )
                if baseline_profile is not None
                else self.max_timeout_ms
            )

            try:
                columns, rows = self._execute_raw(conn, target_sql, timeout_ms=timeout_ms)
                return QueryResult(
                    columns=columns,
                    rows=rows,
                    telemetry=ExecutionTelemetry(
                        fallback_triggered=False,
                        timeout_ms=timeout_ms,
                    ),
                    error=None,
                )
            except Exception as hinted_err:
                logger.warning(
                    "Hinted query failed (%s); triggering automatic baseline fallback",
                    hinted_err,
                )
                try:
                    baseline_cols, baseline_rows = self._execute_raw(
                        conn, unhinted_sql, timeout_ms=self.max_timeout_ms
                    )
                    telemetry = (
                        baseline_profile.telemetry.model_copy()
                        if baseline_profile is not None
                        else ExecutionTelemetry()
                    )
                    telemetry.fallback_triggered = True
                    telemetry.timeout_ms = timeout_ms
                    return QueryResult(
                        columns=baseline_cols,
                        rows=baseline_rows,
                        telemetry=telemetry,
                        error=None,
                    )
                except Exception as baseline_err:
                    logger.error("Baseline fallback query failed: %s", baseline_err)
                    return QueryResult(
                        columns=[],
                        rows=[],
                        telemetry=ExecutionTelemetry(
                            fallback_triggered=True,
                            timeout_ms=timeout_ms,
                        ),
                        error=str(baseline_err),
                    )

        # Unhinted execution
        try:
            columns, rows = self._execute_raw(conn, unhinted_sql, timeout_ms=self.max_timeout_ms)
            return QueryResult(
                columns=columns,
                rows=rows,
                telemetry=ExecutionTelemetry(
                    fallback_triggered=False,
                    timeout_ms=None,
                ),
                error=None,
            )
        except Exception as unhinted_err:
            logger.warning("Query execution failed: %s", unhinted_err)
            return QueryResult(
                columns=[],
                rows=[],
                telemetry=ExecutionTelemetry(
                    fallback_triggered=False,
                    timeout_ms=None,
                ),
                error=str(unhinted_err),
            )
