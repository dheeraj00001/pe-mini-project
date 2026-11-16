# 05 — Critic LLM Structured Dual-Interface Diagnostic Gradient Generator (`CriticLLM`)

**What to build:**
An automated diagnostic critique engine utilizing `Gemma 4 E4B` that analyzes query execution failures and emits structured, four-field natural language textual gradients. Implements two distinct, strongly typed diagnostic interfaces to prevent credit assignment confusion between semantic and physical failure modes: (1) a `SemanticDiagnosticGradient` interface for Phase 1 semantic failures (analyzing runtime compilation errors and tabular result set mismatches against gold outputs), and (2) a `PhysicalDiagnosticGradient` interface for Phase 2 physical regressions (analyzing Adaptive Timeout Guard triggers, latency slowdowns relative to baseline $T_{\text{default}}$, excessive buffer page reads, and ignored/rejected optimizer hints). Both interfaces enforce strict 4-field structures (`Symptom`, `Root Cause Analysis`, `Prompt Deficiency`, `Directional Mutation Directive`) to provide grounded, directional feedback for prompt mutation.

**Blocked by:**
- 01 — Database Execution Sandbox, Transaction Safety & Telemetry (`DatabaseExecutor`)
- 02 — Relational Catalog Reflection & Grounding Context Serializer (`CatalogContextSerializer`)

**Status:** ready-for-agent

- [ ] Define the `SemanticDiagnosticGradient` data contract with four mandatory fields: `failure_symptom`, `root_cause_analysis`, `prompt_deficiency`, and `directional_mutation_directive`.
- [ ] Implement the Phase 1 Critic reasoning workflow: given a question, database schema, failed SQL query, gold vs candidate tabular result diff, and active Semantic Target Prompt, prompt `Gemma 4 E4B` to emit a validated `SemanticDiagnosticGradient`.
- [ ] Define the `PhysicalDiagnosticGradient` data contract with four mandatory fields: `performance_symptom`, `root_cause_analysis`, `prompt_deficiency`, and `directional_mutation_directive`.
- [ ] Implement the Phase 2 Critic reasoning workflow: given a valid SQL query, catalog statistics, baseline JSON plan, actual hinted JSON plan, latency delta, buffer statistics, hint-application verification status, and active Physical Target Prompt, prompt `Gemma 4 E4B` to emit a validated `PhysicalDiagnosticGradient`.
- [ ] Implement strict schema validation and JSON parsing for Critic LLM responses, ensuring all four fields are populated with substantive relational diagnostic reasoning rather than generic feedback.
- [ ] Provide unit tests with mocked LLM outputs and golden execution trace fixtures for syntax errors, result set mismatches, timeout fallbacks, and ignored hints, asserting schema conformity and directive extraction.
