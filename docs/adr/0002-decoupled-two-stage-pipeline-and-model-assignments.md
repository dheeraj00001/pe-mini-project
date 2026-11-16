# 2. Decoupled Two-Stage Pipeline and Model Role Assignments

Date: 2026-11-16
Status: Accepted

## Context

We need an execution pipeline that converts natural language questions into valid SQL and further optimizes that SQL into an efficient physical execution plan, while keeping constrained token decoding tractable and utilizing appropriate models for distinct cognitive tasks.

## Decision

We adopt a **Decoupled Two-Stage Architecture**:
1. **Stage 1 (Semantic SQL Generation)**: Natural language question and schema are converted to relational SQL using **Qwen2.5-Coder-3B-Instruct**, constrained at the token level by **PICARD** to guarantee syntactic and schema validity.
2. **Stage 2 (Physical Plan Optimization)**: The valid SQL from Stage 1, database schema, catalog statistics, and default DBMS `EXPLAIN` plan are analyzed by **Gemma 4 E4B** acting as the **Physical Plan Optimizer** to generate physical execution hintsets (`pg_hint_plan`).
3. **Reasoning Roles**: **Gemma 4 E4B** is assigned to all reasoning-intensive meta-roles: Physical Plan Optimizer (Stage 2), Critic (diagnosing errors and generating textual gradients), and Optimizer (rewriting candidate prompts in the beam pool).

## Consequences

- Qwen2.5-Coder-3B-Instruct provides open-weights access to logits required by PICARD's auto-regressive masking loop.
- Gemma 4 E4B handles high-level combinatorial reasoning and qualitative critique without being constrained by the token-level parser.
- The two prompts (Semantic SQL Prompt and Physical Optimizer Prompt) can be refined independently or co-optimized with clear separation of concerns.
