# 07 — Two-Phase Sequential Optimization Pipeline Orchestrator (`QueryPlanningPipeline`)

**What to build:**
The top-level orchestration pipeline (`QueryPlanningPipeline`) that unifies semantic SQL generation, physical plan optimization, diagnostic critique, and prompt optimization into a staged, sequential training and inference lifecycle. Manages the execution state machine across two distinct, non-overlapping phases: Phase 1 (Semantic Optimization) refines the Semantic SQL Prompt candidate pool on Spider training batches until Execution Accuracy (EX) converges, whereupon it strictly locks and freezes the optimal prompt candidate $P_{\text{SQL}}^*$. Phase 2 (Physical Optimization) utilizes the frozen $P_{\text{SQL}}^*$ to generate valid SQL queries, while iteratively refining the Physical Plan Optimizer Prompt candidate pool ($P_{\text{QO}}$) to maximize Valid Efficiency Score (VES) and execution speedups on PostgreSQL. Exposes an end-to-end user inference interface that accepts natural language questions, extracts database catalog context, generates constrained SQL, synthesizes verified physical hints, executes queries safely with timeout fallback guards, and returns tabular data with runtime telemetry.

**Blocked by:**
- 03 — Constrained Semantic SQL Generator with PICARD Level 3 (`SemanticSQLGenerator`)
- 04 — Physical Plan Optimizer & Hint-Application Verifier (`PhysicalPlanOptimizer`)
- 05 — Critic LLM Structured Dual-Interface Diagnostic Gradient Generator (`CriticLLM`)
- 06 — ProTeGi Prompt Optimizer with UCB Bandit Beam Search (`ProTeGiOptimizer`)

**Status:** ready-for-agent

- [ ] Implement the staged execution state machine enforcing strict sequencing: Phase 1 Semantic Optimization $\to$ Lock & Freeze $P_{\text{SQL}}^*$ $\to$ Phase 2 Physical Optimization $\to$ Lock $P_{\text{QO}}^*$.
- [ ] Execute the Phase 1 training loop: coordinate `SemanticSQLGenerator` (Ticket 3), `DatabaseExecutor` (Ticket 1), `CriticLLM` semantic interface (Ticket 5), and `ProTeGiOptimizer` (Ticket 6) across training mini-batches to optimize Execution Accuracy (EX).
- [ ] Enforce the prompt freezing invariant: ensure the top-ranked semantic prompt $P_{\text{SQL}}^*$ is rendered immutable before Phase 2 initialization, preventing cross-stage credit assignment contamination.
- [ ] Execute the Phase 2 training loop: use frozen $P_{\text{SQL}}^*$ to produce valid SQL, invoke `CatalogContextSerializer` (Ticket 2), run `PhysicalPlanOptimizer` (Ticket 4), execute with timeout fallback in `DatabaseExecutor` (Ticket 1), diagnose performance with `CriticLLM` physical interface (Ticket 5), and mutate the $P_{\text{QO}}$ beam pool via `ProTeGiOptimizer` (Ticket 6).
- [ ] Implement the unified inference interface: accept a natural language question and database connection, run Stage 1 (frozen $P_{\text{SQL}}^*$) and Stage 2 (frozen $P_{\text{QO}}^*$), execute the verified hinted query with automatic fallback, and return tabular query results with execution telemetry.
- [ ] Persist complete optimization state checkpoints, prompt candidate evolution trees, and execution traces in structured JSONL files.
- [ ] Provide end-to-end integration tests using mock mini-batches verifying Phase 1 execution, freezing transitions, Phase 2 optimization, and the final inference pipeline.
