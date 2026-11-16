# 6. Physical Optimizer Input Grounding and Context Representation

Date: 2026-11-16
Status: Accepted

## Context

The Physical Plan Optimizer (**Gemma 4 E4B**) needs sufficient database catalog and engine context to generate physically valid, high-performance optimizer hints (`pg_hint_plan`) without hallucinating non-existent indexes or unexecutable operator combinations.

## Decision

We adopt a **Comprehensive Relational Grounding + Default EXPLAIN Plan** representation:
The input payload provided to Gemma 4 E4B in Stage 2 consists of:
1. **Target SQL Query**: The semantically validated SQL query from Stage 1.
2. **Schema & Index Catalog**: Explicit table definitions, Primary Key / Foreign Key constraints, and all pre-existing database indexes with their indexed column lists.
3. **Database Statistics**: Catalog statistics for referenced tables and predicate columns, including table row counts, distinct value counts (`n_distinct`), and null fractions.
4. **Baseline Execution Plan**: PostgreSQL's default unhinted `EXPLAIN (COSTS, FORMAT TEXT)` output, exposing the engine's default join tree, access paths, and estimated costs/cardinalities.

## Consequences

- Prevents Gemma 4 E4B from emitting hints referencing nonexistent indexes.
- Enables differential reasoning: Gemma 4 E4B inspects where the engine's default cost model made cardinality errors and selectively applies corrective hints.
- Input payloads remain within context window limits by selectively extracting statistics only for tables and columns referenced in the query.
