# 7. PICARD Parsing Tier Selection for Stage 1

Date: 2026-11-16
Status: Accepted

## Context

Stage 1 relies on PICARD to prevent Qwen2.5-Coder-3B-Instruct from generating syntactically invalid or schema-hallucinating SQL. We must balance verification strictness with auto-regressive decoding throughput during iterative mini-batch optimization.

## Decision

We adopt **PICARD Level 3 (Syntax + Table Identifiers + Column Identifiers)**:
1. **Incremental Logit Masking**: At each token generation step, the incremental parser checks candidate token continuations against SQL grammar and the target database catalog.
2. **Schema Verification**: Tokens that would produce invalid SQL syntax, non-existent table names, or unresolved column identifiers are masked out ($-\infty$ logit).
3. **Type Checking Exclusion**: Full relational type-checking (Level 4) is omitted from the decoding loop to avoid recursive type-unification latency penalties over complex subqueries.

## Consequences

- Completely prevents schema hallucination and syntax compilation errors in Stage 1.
- Keeps token decoding throughput fast and tractable across repeated beam pool evaluations on the Spider training set.
- Guarantees that every query proceeding to database execution compiles cleanly.
