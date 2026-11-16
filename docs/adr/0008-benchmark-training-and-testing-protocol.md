# 8. Benchmark Training and Testing Protocol

Date: 2026-11-16
Status: Accepted

## Context

We must establish the benchmark datasets and evaluation protocol for training (prompt refinement) versus final testing (evaluation of semantic correctness and execution efficiency).

## Decision

We adopt a **Strict Split between Optimization Training (Spider) and Generalization Testing (BIRD)**:
1. **Prompt Optimization Training on Spider**:
   - The complete Spider benchmark suite is utilized as the training environment for iterative prompt refinement using ProTeGi.
   - Spider's structured cross-domain schemas and complex multi-table SQL queries provide rich supervision for learning semantic translation and physical query planning heuristics across diverse schemas.
2. **Benchmark Testing on BIRD**:
   - The BIRD benchmark is reserved exclusively for final evaluation and testing.
   - Evaluates the generalization of the refined prompts against real-world database complexity, dirty values, large scale (33.4 GB), and complex joins.
3. **Primary Evaluation Metrics on BIRD**:
   - **Execution Accuracy (EX)**: Validates semantic correctness by comparing query execution result tables against gold standards.
   - **Valid Efficiency Score (VES)**: Validates physical plan efficiency by comparing execution runtimes and costs against the gold execution plans on relational database engines.

## Consequences

- Prevents prompt overfitting: prompts are refined on Spider and tested on the completely unseen schemas, dirty values, and data distributions of BIRD.
- Connects semantic SQL accuracy (from Spider training) with physical execution latency gains (measured via BIRD's VES).
