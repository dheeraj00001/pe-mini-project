# 03 — Constrained Semantic SQL Generator with PICARD Level 3 (`SemanticSQLGenerator`)

**What to build:**
A semantic SQL generation engine utilizing `Qwen2.5-Coder-3B-Instruct` coupled with incremental token logit filtering via PICARD Level 3. Intercepts candidate token logits during autoregressive decoding to enforce SQL syntax grammar, table identifier membership, and column identifier validity against the active PostgreSQL database catalog (from Ticket 2). Because Level 3 parsing restricts syntax and schema identifiers but omits recursive relational type-checking (Level 4), it prevents syntax errors and schema hallucinations but does not guarantee 100% runtime executability. Therefore, the generator couples constrained decoding with mandatory execution-based validation via the database sandbox (Ticket 1). Emits standard PostgreSQL ANSI SQL (avoiding SQLite-specific idioms like `strftime`, backtick quoting, or untyped operations), executes candidate queries against PostgreSQL, and evaluates Execution Accuracy (EX) against benchmark gold result sets.

**Blocked by:**
- 01 — Database Execution Sandbox, Transaction Safety & Telemetry (`DatabaseExecutor`)
- 02 — Relational Catalog Reflection & Grounding Context Serializer (`CatalogContextSerializer`)

**Status:** ready-for-agent

- [ ] Implement an incremental token logit filter for `Qwen2.5-Coder-3B-Instruct` implementing PICARD Level 3 constraints (SQL syntax rules, catalog table identifier existence, and table-scoped column identifier validity).
- [ ] Mask illegal candidate tokens ($-\infty$ logit penalty) at each autoregressive generation step to eliminate table hallucinations, column hallucinations, and malformed SQL tokens.
- [ ] Define PostgreSQL ANSI SQL dialect directives in the Target Prompt, ensuring generated queries conform to PostgreSQL syntax rather than source SQLite benchmark quirks (e.g., proper identifier quoting, standard date/time functions, strict type casting).
- [ ] Enforce mandatory execution-based validation: dispatch generated SQL to `DatabaseExecutor` (Ticket 1) to trap runtime exceptions (e.g., division by zero, type mismatches, complex subquery constraints) that fall outside Level 3 parser checks.
- [ ] Implement Execution Accuracy (EX) evaluation: compare candidate query execution outputs against gold query result sets using relational multiset (bag) equality, handling row order invariance and data type coercion.
- [ ] Provide unit and integration tests verifying logit masking on invalid SQL sequences, schema identifier gating against catalog fixtures, dialect compliance, and Execution Accuracy scoring.
