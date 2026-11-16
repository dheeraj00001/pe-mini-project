# 9. Structured Diagnostic Textual Gradients for the Critic LLM

Date: 2026-11-16
Status: Accepted

## Context

Unstructured textual feedback in prompt optimization loops leads to erratic prompt drift and superficial rewrites. The Critic LLM (**Gemma 4 E4B**) needs a consistent diagnostic protocol so the Optimizer LLM can apply precise, targeted mutations to prompt directives and exemplars.

## Decision

We adopt a **4-Field Structured Diagnostic Gradient** schema:
For every mini-batch failure or latency regression during optimization on Spider, the Critic LLM emits a structured diagnostic with four explicit fields:
1. **Failure Symptom**: The empirical discrepancy observed during execution (e.g., result set mismatch, syntax compile error, or execution runtime regression / timeout).
2. **Root Cause Analysis**: The technical relational database diagnosis (e.g., missing join predicate, improper aggregation, or cardinality misestimation triggering an inappropriate `NestLoop`).
3. **Prompt Deficiency**: The exact location and nature of the omission or ambiguity in the current Target Prompt (e.g., in Operational Directives or Exemplar Bank).
4. **Directional Mutation Directive**: The concrete semantic instruction directing the Optimizer LLM on how to adjust the directives or replace exemplars in the opposite semantic direction of the error.

## Consequences

- Prevents vague or hallucinated prompt edits by anchoring mutations in verified execution discrepancies.
- Provides a human-readable optimization trace explaining every prompt mutation across training iterations.
- Standardizes gradient aggregation across mini-batches before executing beam expansion.
