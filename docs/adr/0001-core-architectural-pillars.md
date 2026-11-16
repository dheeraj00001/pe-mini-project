# 1. Core Architectural Pillars for Iterative SQL Query Planning

Date: 2026-11-16
Status: Accepted

## Context

We are designing an automated system to refine prompts for SQL query generation and physical query planning. We evaluated multiple paradigms across four areas: textual prompt optimization, query optimization, constrained decoding, and benchmark evaluation.

## Decision

We adopt four foundational architectural pillars:
1. **Optimization Engine (ProTeGi)**: Iterative prompt optimization using mini-batches of failure/slow query instances, LLM-generated natural language critiques (textual gradients), LLM prompt editing in the opposite semantic direction, and beam search with bandit selection to maintain a pool of promising candidate prompts.
2. **Physical Query Planning (LLM-QO)**: Leveraging LLM reasoning over SQL syntax, relational schema, and database statistics (cardinalities, sizes, histograms) to generate physical execution plans through optimizer hints (join orders, join operators, scan methods).
3. **Execution Reliability (PICARD)**: Token-level incremental AST parsing during auto-regressive decoding to mask illegal logits against SQL grammar and relational catalog constraints.
4. **Benchmarking & Evaluation (Spider & BIRD)**: Training prompt optimization on Spider (rich structured cross-domain queries) and evaluating final generalizability on BIRD (real-world dirty databases, Execution Accuracy, and Valid Efficiency Score).

## Consequences

- The optimization loop relies on discrete beam search over prompt candidates rather than single-trajectory mutations.
- The system must communicate with a relational database engine capable of accepting optimizer hints (e.g., PostgreSQL with `pg_hint_plan`).
- Inference requires access to token-level logits for PICARD-based constrained parsing, or an incremental grammar parser interface.
- Evaluation requires database engines with loaded Spider and BIRD instances to execute queries and extract `EXPLAIN ANALYZE` runtimes and results.
