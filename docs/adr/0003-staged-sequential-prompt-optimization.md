# 3. Staged Sequential Prompt Optimization Schedule

Date: 2026-11-16
Status: Accepted

## Context

Optimizing both semantic SQL translation and physical query planning simultaneously creates credit assignment coupling: execution runtime metrics are meaningless if the generated SQL returns semantically incorrect or empty result sets.

## Decision

We adopt a **Staged Sequential Optimization Schedule**:
1. **Phase 1 (Semantic Accuracy)**: Optimize the Semantic SQL Prompt ($P_{SQL}$) using ProTeGi on the Spider training benchmark. The objective is to maximize Execution Accuracy (EX). The Critic LLM evaluates logical mismatches against gold outputs to generate textual gradients.
2. **Phase 2 (Physical Plan Efficiency)**: Freeze the optimal Semantic SQL Prompt ($P_{SQL}^*$). Optimize the Physical Optimizer Prompt ($P_{QO}$) using ProTeGi. The objective is to maximize Valid Efficiency Score (VES) and minimize query latency on PostgreSQL. The Critic LLM analyzes `EXPLAIN (ANALYZE, BUFFERS)` outputs and cardinality estimation errors to generate physical plan textual gradients.

## Consequences

- Prevents noisy gradient interference between semantic logic errors and physical execution bottlenecks.
- Enables modular evaluation: reports isolated improvements in SQL generation accuracy (Phase 1) and isolated execution speedups over native DBMS cost models (Phase 2).
- Phase 2 training instances operate on reliable, verified SQL queries.
