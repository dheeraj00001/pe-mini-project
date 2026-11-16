# 01 — Database Execution Sandbox, Transaction Safety & Telemetry (`DatabaseExecutor`)

**What to build:**
A sandboxed database execution engine that securely executes arbitrary SQL queries (with or without `pg_hint_plan` optimizer hints) against target PostgreSQL database instances. All queries execute inside strict read-only transactions (`SET TRANSACTION READ ONLY`) with automatic rollback on completion or failure to ensure complete state and resource isolation. The executor profiles the baseline unhinted query runtime ($T_{\text{default}}$), enforces an Adaptive Timeout Guard ($T_{\text{timeout}} = \min(1.2 \times T_{\text{default}}, \text{MAX\_TIMEOUT})$) via dynamic PostgreSQL statement cancellation (`statement_timeout`), and automatically falls back to the baseline execution plan and result set whenever a hinted query times out or regresses. Parses and emits structured telemetry from `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` capturing planning time, execution runtime, buffer hit/miss page metrics, and fallback status. Includes a benchmark migration loading utility that populates PostgreSQL database instances from Spider and BIRD SQLite sources with schema and row-count verification.

**Blocked by:** None — can start immediately.

**Status:** closed

- [x] Execute all candidate queries inside isolated transactions configured with `SET TRANSACTION READ ONLY;` followed by mandatory `ROLLBACK;` to guarantee zero state modification.
- [x] Enforce the Adaptive Timeout Guard cutoff ($T_{\text{timeout}} = \min(1.2 \times T_{\text{default}}, \text{MAX\_TIMEOUT})$) using PostgreSQL `SET LOCAL statement_timeout` to cancel runaway or regressive query plans cleanly.
- [x] Implement automatic baseline fallback: if a hinted query triggers a timeout or execution error, cancel the statement, roll back the transaction, run the unhinted baseline query, and return the baseline tabular results with `fallback_triggered = True`.
- [x] Parse `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` payloads into structured execution telemetry capturing actual total runtime (ms), planning time (ms), shared hit blocks, shared read blocks, and memory/disk workmem usage.
- [x] Build a database migration and loader harness that imports Spider and BIRD benchmark SQLite databases into designated PostgreSQL schemas (`pg_namespace`), verifying table definitions, column types, and row count integrity.
- [x] Provide comprehensive unit and integration tests verifying read-only enforcement, statement cancellation under simulated Cartesian joins, baseline fallback mechanics, and structured JSON telemetry extraction.
