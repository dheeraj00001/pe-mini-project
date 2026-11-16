# 08 — Benchmark Evaluation Suite, Dialect Migration & Telemetry Reporter (`BenchmarkRunner`)

**What to build:**
A comprehensive benchmark evaluation CLI suite and dialect migration verification harness for evaluating the prompt-refined query planning pipeline. Manages the complete dataset and execution lifecycle for the **Spider** (training/validation) and **BIRD** (cross-domain dirty test) benchmarks under strict train/validation/test isolation. Implements an automated SQLite-to-PostgreSQL database migration utility that converts SQLite benchmark databases into dedicated PostgreSQL schemas with appropriate type mappings and index definitions. Incorporates a dialect verification harness that runs benchmark gold queries on both SQLite and PostgreSQL to verify tabular result equivalence (multiset bag equality) before running evaluations. Implements a rigorous repeated execution measurement protocol (cache warmup run followed by repeated timed trials with trimmed-mean aggregation) to eliminate transient cache jitter. Formally separates and reports two distinct performance metrics: (1) the official BIRD Valid Efficiency Score (VES) comparing model runtime against benchmark gold queries, and (2) custom PostgreSQL native-plan speedup ratios ($T_{\text{native}} / T_{\text{hinted}}$) and buffer read reductions measuring acceleration over PostgreSQL's unhinted cost-based optimizer. Emits publication-grade Markdown and JSON comparative reports.

**Blocked by:**
- 07 — Two-Phase Sequential Optimization Pipeline Orchestrator (`QueryPlanningPipeline`).

**Status:** ready-for-agent

- [ ] Implement an automated SQLite-to-PostgreSQL migration module that converts Spider and BIRD `.sqlite` / `.db` files into PostgreSQL schemas, mapping SQLite types to PostgreSQL data types (`TEXT`, `NUMERIC`, `INTEGER`, `TIMESTAMP`) and preserving table/index structures.
- [ ] Implement a benchmark dialect verification harness: execute benchmark reference gold queries on both native SQLite and migrated PostgreSQL instances, asserting 100% tabular result set equivalence (bag equality) to certify ground-truth migration fidelity.
- [ ] Enforce strict dataset split isolation: restrict Spider instances strictly to Phase 1 and Phase 2 training/validation runs, and reserve BIRD instances exclusively for final out-of-domain test evaluation.
- [ ] Implement a repeated runtime measurement protocol: execute a mandatory unmeasured warmup run followed by multiple timed execution runs (e.g., 3–5 trials), reporting trimmed-mean execution latencies to filter out OS caching and transient hardware noise.
- [ ] Formally separate and calculate the official BIRD Valid Efficiency Score (VES) comparing model execution time against benchmark gold reference query runtimes.
- [ ] Separately compute and report PostgreSQL native-plan performance metrics: native speedup ratio ($T_{\text{native}} / T_{\text{hinted}}$), buffer read/hit reductions, and fallback rates over PostgreSQL's native cost-based optimizer.
- [ ] Generate comprehensive evaluation reports in Markdown and JSON formats, breaking down Execution Accuracy (EX), VES, speedup ratios, and fallback rates across query complexity categories (Simple, Moderate, Challenging).
- [ ] Provide unit and integration tests verifying migration DDL generation, dialect equivalence validation, repeated latency calculation routines, and metric computation logic.
