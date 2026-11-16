# 4. Physical Plan Action Space and Engine Regression Guards

Date: 2026-11-16
Status: Accepted

## Context

Generating physical optimizer hints using an LLM introduces the risk of catastrophic plan regressions (e.g., nested loops on large tables) that could hang the database engine and stall prompt optimization loops.

## Decision

We adopt a **Standard pg_hint_plan Action Space with Adaptive Timeout Fallback**:
1. **Action Space**: **Gemma 4 E4B** outputs PostgreSQL-compliant `pg_hint_plan` comment blocks covering:
   - *Join Order*: `Leading((t1 (t2 t3)))`
   - *Join Algorithms*: `HashJoin`, `MergeJoin`, `NestLoop`
   - *Access Paths*: `IndexScan`, `SeqScan`, `IndexOnlyScan`
2. **Adaptive Timeout Guard**: Before executing a hinted plan, the default PostgreSQL plan runtime ($T_{\text{default}}$) is profiled. The hinted execution is restricted by an adaptive timeout:
   $$T_{\text{timeout}} = \min(1.2 \times T_{\text{default}}, \text{MAX\_TIMEOUT})$$
3. **Automatic Fallback & Telemetry**: If a hinted plan exceeds $T_{\text{timeout}}$ or yields higher latency than $T_{\text{default}}$, the engine automatically falls back to the default execution plan. The regression delta and plan divergence are captured as a high-signal negative textual gradient for the Critic LLM (**Gemma 4 E4B**).

## Consequences

- Prevents engine deadlocks and long-tail blocking during training and evaluation.
- Provides differential performance feedback (runtime deltas and buffer hit differences) to directly guide prompt mutations.
- Limits physical hint generation strictly to engines supporting `pg_hint_plan` (PostgreSQL / OpenGauss).
