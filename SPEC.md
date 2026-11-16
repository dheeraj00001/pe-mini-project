# System Specification: Iterative Prompt Refinement for Automated SQL Query Planning via TextGrad

## Problem Statement

Database query optimizers in relational database management systems (DBMS) such as PostgreSQL rely on traditional cost models, static heuristics, and simplifying assumptions (e.g., attribute value independence and uniform data distribution). When processing complex multi-table analytical queries, inaccurate cardinality estimations frequently cause the optimizer to select catastrophic physical execution plans—such as choosing slow nested loop joins over hash joins or scanning entire tables sequentially instead of utilizing composite indexes.

Concurrently, large language models (LLMs) have emerged as powerful translators from natural language to SQL, but they suffer from two critical limitations:
1. They frequently hallucinate non-existent database tables, columns, or invalid SQL grammar unless strictly constrained.
2. Even when generating semantically correct SQL, general-purpose LLMs lack awareness of physical database execution costs, table cardinalities, and disk I/O, often producing queries that execute orders of magnitude slower than optimal plans.

Manually engineering prompts that instruct LLMs to both generate valid relational SQL and reason about physical execution plans is brittle, non-portable, and unsustainable across diverse database schemas.

## Solution

An automated, two-stage system that leverages natural language gradient descent (ProTeGi / TextGrad) to iteratively refine prompts for automated SQL generation and physical query planning:

1. **Stage 1 (Semantic SQL Generation)**: Uses a dedicated coding model (`Qwen2.5-Coder-3B-Instruct`) operating under token-level constrained decoding via **PICARD (Level 3)**. This guarantees that generated SQL is 100% syntactically correct and references only existing tables and columns in the target database catalog.
2. **Stage 2 (Physical Plan Optimization)**: Uses a reasoning model (`Gemma 4 E4B`) that inspects the valid SQL query alongside schema constraints, pre-existing indexes, catalog statistics (row counts, `n_distinct`, null fractions), and PostgreSQL's baseline unhinted `EXPLAIN` plan. It emits PostgreSQL `pg_hint_plan` directives (`Leading`, `HashJoin`, `IndexScan`) to force optimal physical execution.
3. **Execution Safety Guard**: An adaptive execution timeout cutoff ($\min(1.2 \times T_{\text{default}}, \text{MAX\_TIMEOUT})$) terminates regressive queries early and automatically falls back to PostgreSQL's default plan.
4. **Staged Prompt Refinement Loop**:
   - **Phase 1**: Iteratively refines the Semantic SQL Prompt on the **Spider** benchmark to maximize **Execution Accuracy (EX)**.
   - **Phase 2**: Freezes the semantic prompt and iteratively refines the Physical Optimizer Prompt on Spider to maximize **Valid Efficiency Score (VES)** and minimize execution latency.
   - The **Critic LLM** (`Gemma 4 E4B`) diagnoses execution failures and plan bottlenecks into structured 4-field textual gradients, while the **Optimizer LLM** (`Gemma 4 E4B`) maintains and mutates a beam pool ($B=4, k=3$) of prompt candidates using UCB bandit pruning.
5. **Generalization Testing**: Final evaluation is conducted on the real-world, dirty-data **BIRD** benchmark to measure Execution Accuracy (EX), Valid Efficiency Score (VES), and net latency reduction against native PostgreSQL.

---

## User Stories

1. As a database researcher, I want the system to parse and mask candidate token logits during auto-regressive SQL generation against the active database schema catalog, so that generated queries never fail due to hallucinated table or column names.
2. As a database researcher, I want the system to enforce PICARD Level 3 parsing rules during decoding, so that syntax and schema validation happen incrementally without the heavy latency overhead of recursive type unification.
3. As a database engineer, I want the Physical Plan Optimizer to receive the database's pre-existing index catalog and column statistics in its input prompt, so that generated optimizer hints reference only valid indexes and realistic selectivity distributions.
4. As a database engineer, I want the Physical Plan Optimizer to inspect the default unhinted PostgreSQL `EXPLAIN` plan, so that it can perform differential reasoning to identify and correct cardinality underestimations.
5. As a database administrator, I want Gemma 4 E4B to output execution directives using standardized `pg_hint_plan` syntax, so that physical plan choices can be injected directly into production-grade PostgreSQL engines without modifying DBMS internals.
6. As a database administrator, I want the system to enforce an Adaptive Timeout Guard during hint-guided execution, so that bad join orders or Cartesian products never lock or freeze the database server.
7. As a system operator, I want the query execution engine to automatically fall back to the default DBMS plan if a hinted query times out or regresses, so that query execution is guaranteed to complete safely.
8. As a prompt optimization researcher, I want the optimization loop to execute sequentially in two stages (Phase 1 for semantic accuracy, Phase 2 for plan efficiency), so that physical execution latency is only measured and optimized on semantically correct queries.
9. As a prompt optimization researcher, I want the Critic LLM to emit 4-field diagnostic gradients (Failure Symptom, Root Cause Analysis, Prompt Deficiency, Directional Mutation Directive), so that prompt edits are anchored in exact execution telemetry rather than generic commentary.
10. As a prompt optimization researcher, I want the Optimizer LLM to mutate both operational directives and few-shot exemplars within the target prompt, so that the prompt improves on both abstract rules and concrete syntactic demonstrations.
11. As a prompt optimization researcher, I want the prompt optimizer to maintain a beam search pool of size 4 with an expansion factor of 3, so that multiple promising prompt lineages are tracked and local minima are avoided.
12. As a system evaluator, I want the prompt optimizer to apply UCB bandit pruning over validation mini-batches, so that unpromising prompt variants are discarded early without burning API/compute budgets.
13. As an empirical researcher, I want the prompt refinement training to run across the diverse, cross-domain queries of the Spider benchmark, so that the learned planning heuristics generalize across many relational schemas.
14. As an empirical researcher, I want the final test evaluation to be executed on the BIRD benchmark, so that our refined prompts are rigorously validated against large-scale, dirty, real-world databases.
15. As an evaluator, I want the system to compute the Valid Efficiency Score (VES) on test queries, so that the trade-off between semantic correctness and physical execution acceleration is formally quantified.
16. As an evaluator, I want the system to log differential telemetry (runtime deltas, buffer page reads, and fallback frequencies), so that we can audit the physical plan optimizer's speedup over PostgreSQL's native cost model.
17. As a data analyst, I want to submit a plain English question against a relational database, so that I receive the exact tabular result without needing to know SQL or database internals.
18. As a developer, I want all domain vocabulary (e.g., Textual Gradient, Optimizer Hint, Adaptive Timeout Guard, Beam Pool) to adhere to the shared project glossary, so that system telemetry and prompt instructions remain unambiguous across models.

---

## Implementation Decisions

### Architectural Seams & Interfaces

The system is structured around three primary functional seams and one top-level system seam:

1. **Semantic Generation Seam (`SemanticSQLGenerator`)**:
   - *Input*: Natural Language Question, Relational Database Schema Catalog.
   - *Active Model*: `Qwen2.5-Coder-3B-Instruct` coupled with an incremental token-level logit filter.
   - *Contract*: Must return a syntactically valid relational SQL string guaranteed to compile against the database catalog.

2. **Physical Plan Optimization Seam (`PhysicalPlanOptimizer`)**:
   - *Input*: Valid SQL Query, Relational Schema & Index Catalog, Referenced Column Statistics (`n_distinct`, null fractions, row counts), Baseline `EXPLAIN (COSTS, FORMAT TEXT)` Plan.
   - *Active Model*: `Gemma 4 E4B`.
   - *Contract*: Must return a PostgreSQL-compliant `/*+ ... */` optimizer hint string covering `Leading`, join operators (`HashJoin`, `MergeJoin`, `NestLoop`), and access paths (`IndexScan`, `SeqScan`).

3. **Execution & Telemetry Sandbox Seam (`DatabaseExecutor`)**:
   - *Input*: Valid SQL Query, Optional Optimizer Hint String, Baseline Plan Profile.
   - *Contract*: Executes the query in a transactional sandbox with timeout enforcement ($T_{\text{timeout}} = \min(1.2 \times T_{\text{default}}, \text{MAX\_TIMEOUT})$). Emits tabular result sets, runtime latency (ms), buffer hit/miss metrics, and a fallback flag.

4. **Iterative Textual Gradient Optimizer Seam (`ProTeGiOptimizer`)**:
   - *Input*: Mini-batch validation instances, Active Target Prompt Candidates, Optimization Phase (Semantic vs. Physical).
   - *Active Roles*: Critic LLM (`Gemma 4 E4B`) and Optimizer LLM (`Gemma 4 E4B`).
   - *Contract*: Generates 4-field diagnostic gradients, synthesizes mutated prompt candidates, and returns the pruned beam pool ranked by performance metrics.

5. **Top-Level End-to-End System Seam (`QueryPlanningPipeline`)**:
   - *Interface*: Accepts a natural language query and database connection; coordinates the semantic translation, physical hint injection, and sandboxed execution; returns final query results and efficiency telemetry.

### Architectural Constraints & Invariants

- **No DBMS Kernel Modifications**: The system interacts strictly with standard relational engines via SQL queries, schema reflection, `EXPLAIN (ANALYZE, BUFFERS)` commands, and standard `pg_hint_plan` extension comments.
- **Logit-Level Parsing Isolation**: Constrained decoding is strictly isolated to Stage 1 (Qwen2.5-Coder-3B-Instruct). Gemma 4 E4B generates standard text hints without token masking.
- **Strict Two-Phase Freezing**: Phase 2 optimization cannot begin until Phase 1 has completed and the top-performing $P_{SQL}^*$ prompt candidate is locked.
- **Prompt Representation Invariant**: Target prompts must always maintain the dual structure of *Operational Directives* and *Exemplar Bank* to ensure balanced high-level guidance and concrete syntax demonstrations.

---

## Testing Decisions

### What Makes a Good Test
- Tests must verify observable external behavior and contract fulfillment at the designated seams, never internal model weights, scratch variables, or intermediate prompt wording.
- Deterministic components (PICARD token masking, database schema extraction, timeout fallback, UCB bandit ranking calculation, VES formula computation) must be covered with comprehensive unit tests.
- Non-deterministic LLM components must be tested against recorded golden execution traces (fixtures) for prompt parsing, hint syntax validation, and gradient schema conformity.

### Modules to Be Tested
1. **PICARD Level 3 Token Masker**: Tested against known invalid SQL tokens, non-existent table strings, and non-existent column strings to confirm logits are masked to $-\infty$.
2. **Database Engine & Fallback Guard**: Tested with synthetic slow queries (e.g., artificial cartesian joins) to verify that queries exceeding $1.2 \times T_{\text{default}}$ are aborted and default plan results are returned.
3. **Structured Gradient Parser**: Tested to ensure the Critic LLM output conforms strictly to the 4-field schema (Failure Symptom, Root Cause, Prompt Deficiency, Directional Mutation).
4. **Bandit Pruning Algorithm**: Tested to confirm that UCB scores correctly rank and cull underperforming prompt candidates across mini-batch steps.
5. **VES Metric Calculator**: Tested with known execution times to verify mathematical equivalence to the BIRD benchmark specification.

---

## Out of Scope

- **Neural Network Weight Training / Fine-Tuning**: No model weights will be updated via gradient descent or backpropagation. All optimization occurs exclusively in natural language prompt space via ProTeGi / TextGrad.
- **Custom DBMS Kernel Development**: We will not build or modify database storage engines, query parsers, or execution runtimes. Standard PostgreSQL with `pg_hint_plan` is the designated execution target.
- **Non-Relational / NoSQL Databases**: Document stores, graph databases, and key-value stores (e.g., MongoDB, Neo4j, Redis) are out of scope.
- **Dynamic Database DDL / Write Operations**: Data definition (`CREATE`, `DROP`, `ALTER`) and write transactions (`INSERT`, `UPDATE`, `DELETE`) are strictly out of scope. The system operates solely on read-only analytical queries (`SELECT`).
- **Graphical User Interface (GUI)**: Building a web or mobile frontend interface is out of scope. The deliverables comprise modular Python libraries, CLI test runners, and evaluation pipelines.

---

## Further Notes

- **Model Availability**: Qwen2.5-Coder-3B-Instruct is run locally or via an inference engine providing logit bias / logit filter access required by PICARD. Gemma 4 E4B is utilized via an inference API or local server for reasoning roles.
- **Reproducibility**: All benchmark splits, prompt candidate lineages, generated diagnostic gradients, and execution runtime logs are recorded to reproducible JSONL trace artifacts.
- **Document Precedence**: This specification implements and adheres directly to Architecture Decision Records [`docs/adr/0001`](file:///c:/Users/Gurijala%20Dheeraj/Desktop/pe-mini-project/docs/adr/0001-core-architectural-pillars.md) through [`docs/adr/0009`](file:///c:/Users/Gurijala%20Dheeraj/Desktop/pe-mini-project/docs/adr/0009-structured-diagnostic-textual-gradients.md) and the domain terminology in [`CONTEXT.md`](file:///c:/Users/Gurijala%20Dheeraj/Desktop/pe-mini-project/CONTEXT.md).
