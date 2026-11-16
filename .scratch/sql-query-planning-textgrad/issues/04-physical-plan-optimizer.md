# 04 — Physical Plan Optimizer & Hint-Application Verifier (`PhysicalPlanOptimizer`)

**What to build:**
A physical query optimization engine utilizing `Gemma 4 E4B` that synthesizes PostgreSQL `/*+ ... */` optimizer hints (`pg_hint_plan`) to guide physical query execution. Consumes a valid SQL query, table constraints, physical index catalog, column selectivity statistics, and baseline unhinted `EXPLAIN (COSTS, FORMAT JSON)` plan (from Ticket 2). Employs a pre-execution validator that parses the generated hint string to verify `pg_hint_plan` grammar and ensures that all referenced table aliases and index names genuinely exist in the query AST and database catalog. Following execution in the sandbox (Ticket 1), performs post-execution actual plan inspection on `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` to confirm that PostgreSQL actually applied the requested join orders, join operators, and scan methods (rather than silently ignoring them due to planner limitations or alias mismatches) before accepting and recording any performance measurements.

**Blocked by:**
- 01 — Database Execution Sandbox, Transaction Safety & Telemetry (`DatabaseExecutor`)
- 02 — Relational Catalog Reflection & Grounding Context Serializer (`CatalogContextSerializer`)

**Status:** ready-for-agent

- [ ] Implement the prompt interface for `Gemma 4 E4B` to reason over baseline JSON execution plans, cardinality distributions, and index catalogs to synthesize valid `/*+ ... */` optimizer hints (`Leading`, `HashJoin`, `MergeJoin`, `NestLoop`, `IndexScan`, `SeqScan`, `IndexOnlyScan`).
- [ ] Build a pre-execution hint validator that checks `pg_hint_plan` syntax and validates that referenced table aliases exist in the target query AST and that referenced indexes exist in the physical index catalog.
- [ ] Implement pre-execution rejection: abort execution and return diagnostic errors if the LLM generates invalid hint syntax, non-existent table aliases, or unindexed column scans.
- [ ] Implement post-execution plan inspection: analyze the executed `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` plan tree and PostgreSQL warning telemetry to certify that `pg_hint_plan` actually applied the requested physical plan operators.
- [ ] Enforce hint-application verification: if hints were silently ignored by the DBMS planner, mark the attempt as unverified, reject runtime speedup metrics, and emit an explicit hint-ignored diagnostic flag.
- [ ] For verified hinted executions, record differential telemetry: compute native speedup ratio ($T_{\text{default}} / T_{\text{hinted}}$), buffer read/hit reductions, and join tree differences against the baseline plan.
- [ ] Provide unit and integration tests covering hint syntax validation, alias/index checking, detection of ignored hints in plan JSON, and differential telemetry computation.
