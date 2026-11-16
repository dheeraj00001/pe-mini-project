"""Target Prompt and PostgreSQL ANSI Dialect Directives for Semantic SQL Generation."""

from __future__ import annotations
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt

POSTGRES_OPERATIONAL_DIRECTIVES = """1. Dialect & Standards:
- Generate standard, ANSI-compliant PostgreSQL SQL queries.
- Do NOT use SQLite-specific syntax or idioms:
  * Never use SQLite backtick (`) quoting; use standard double quotes (") only when necessary for reserved words or mixed-case identifiers.
  * Never use SQLite `strftime('%Y', col)`; use PostgreSQL `EXTRACT(YEAR FROM col)` or `DATE_TRUNC('year', col)`.
  * Never use SQLite `IFNULL(a, b)`; use standard `COALESCE(a, b)`.
  * Never use untyped operations; use explicit PostgreSQL casting syntax `expr::type` or `CAST(expr AS type)` (e.g. `val::float`, `col::date`).
  * For string concatenation, use `||` or `CONCAT(...)`.

2. Schema Grounding & Integrity:
- Reference ONLY tables and columns explicitly defined in the provided active database schema.
- Do NOT hallucinate non-existent tables or columns.
- Disambiguate column names across joined tables using table names or table aliases (e.g. `c.customer_id`).

3. Division & Calculation Safety:
- Avoid division-by-zero runtime exceptions by using `NULLIF(divisor, 0)`.
- When calculating ratios or averages of integers, cast to float `::float` or `* 1.0` to preserve precision.

4. Output Format:
- Output ONLY the executable SQL query ending with a semicolon (;).
- Do not include explanatory text, commentary, or markdown fences (```sql)."""

DEFAULT_EXEMPLAR_BANK = [
    PromptExemplar(
        question="Find the total revenue and transaction count for each product category in 2023, ordering from highest to lowest revenue.",
        sql="SELECT c.category_name, COUNT(t.transaction_id) AS transaction_count, COALESCE(SUM(t.amount::float), 0.0) AS total_revenue FROM categories AS c JOIN products AS p ON c.category_id = p.category_id JOIN transactions AS t ON p.product_id = t.product_id WHERE EXTRACT(YEAR FROM t.transaction_date) = 2023 GROUP BY c.category_name ORDER BY total_revenue DESC;",
        explanation="Demonstrates multi-table joins, PostgreSQL EXTRACT for year filtering, COALESCE with float cast, and aggregation.",
    ),
    PromptExemplar(
        question="What is the average order discount percentage across all completed orders where shipping took more than 5 days?",
        sql="SELECT ROUND(AVG(o.discount_rate::float * 100.0)::numeric, 2) AS avg_discount_pct FROM orders AS o WHERE o.status = 'Completed' AND (o.delivery_date - o.order_date) > 5;",
        explanation="Demonstrates date arithmetic, safe float calculations, and numeric rounding in PostgreSQL.",
    ),
    PromptExemplar(
        question="List all departments that currently have more than 10 active employees, along with the employee count.",
        sql="SELECT d.department_name, COUNT(e.employee_id) AS active_employee_count FROM departments AS d JOIN employees AS e ON d.department_id = e.department_id WHERE e.is_active = TRUE GROUP BY d.department_name HAVING COUNT(e.employee_id) > 10 ORDER BY active_employee_count DESC;",
        explanation="Demonstrates boolean column filtering, GROUP BY, and HAVING clause filtering.",
    ),
]


def create_default_semantic_prompt() -> SemanticPrompt:
    """Creates the standard initial Target Prompt candidate for Semantic SQL Generation."""
    return SemanticPrompt(
        operational_directives=POSTGRES_OPERATIONAL_DIRECTIVES,
        exemplars=list(DEFAULT_EXEMPLAR_BANK),
    )
