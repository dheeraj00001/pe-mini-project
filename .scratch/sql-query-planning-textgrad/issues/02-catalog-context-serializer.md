# 02 — Relational Catalog Reflection & Grounding Context Serializer (`CatalogContextSerializer`)

**What to build:**
A metadata extraction and context serialization engine that reflects PostgreSQL catalog state to ground downstream LLM reasoning in verified database realities. Queries PostgreSQL system catalogs (`pg_class`, `pg_attribute`, `pg_stats`, `pg_constraint`, `pg_namespace`, `pg_index`) to extract complete table definitions, schema namespaces, primary/foreign key/check constraints, physical index definitions (index names, index types, indexed column orderings), estimated table row counts (`reltuples`), and column distribution statistics (`n_distinct`, null fractions, most common values). Internally executes baseline unhinted `EXPLAIN (COSTS, FORMAT JSON)` queries to extract structured JSON execution plan trees (revealing the default join tree, scan types, estimated startup/total costs, and cardinality estimates). Serializes this relational context into compact, schema-grounded prompt sections for the Semantic SQL Generator and Physical Plan Optimizer while staying within token limits.

**Blocked by:** 01 — Database Execution Sandbox, Transaction Safety & Telemetry (`DatabaseExecutor`).

**Status:** ready-for-agent

- [ ] Query `pg_namespace`, `pg_class`, `pg_attribute`, and `pg_constraint` to reflect table schemas, column data types, nullability, primary keys, foreign key relationships, and check constraints scoped to target benchmark schemas.
- [ ] Query `pg_index` and `pg_class` to extract complete physical index definitions, capturing index names, index access methods (B-tree, Hash), unique flags, and indexed column sequences.
- [ ] Query `pg_stats` and `pg_class` to retrieve table row count estimates (`reltuples`, `relpages`) and column statistics (`n_distinct`, `null_frac`, correlation, and histogram bounds) selectively for tables involved in the query.
- [ ] Execute unhinted `EXPLAIN (COSTS, FORMAT JSON)` and parse the JSON execution plan tree internally into a structured representation of the default join tree, join operators, and scan access methods.
- [ ] Implement a serializer that formats schema constraints, index definitions, column statistics, and baseline JSON plan trees into clean, deterministic Markdown/text context blocks for LLM prompt injection.
- [ ] Provide comprehensive unit and integration tests verifying multi-namespace resolution, foreign key constraint extraction, accurate index catalog mapping, and robust JSON execution plan parsing.
