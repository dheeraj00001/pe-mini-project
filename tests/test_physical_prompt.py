from sql_query_planning.optimizer.models import (
    PhysicalPrompt,
    PhysicalPromptExemplar,
)
from sql_query_planning.optimizer.prompt import create_default_physical_prompt


def test_physical_prompt_exemplar_creation():
    exemplar = PhysicalPromptExemplar(
        sql="SELECT * FROM customers c JOIN orders o ON c.id = o.customer_id;",
        baseline_plan_summary="Default Hash Join on c and o with Seq Scan on orders",
        hints="/*+ Leading((c o)) IndexScan(o idx_orders_customer_id) */",
        explanation="Forces IndexScan on orders using foreign key index to eliminate full table scan",
    )
    assert exemplar.sql.startswith("SELECT")
    assert "Leading((c o))" in exemplar.hints
    assert exemplar.explanation is not None


def test_physical_prompt_format_prompt():
    prompt = PhysicalPrompt(
        operational_directives="Synthesize valid pg_hint_plan directives for PostgreSQL.",
        exemplars=[
            PhysicalPromptExemplar(
                sql="SELECT c.name, o.total FROM customers c JOIN orders o ON c.id = o.customer_id;",
                hints="/*+ Leading((c o)) HashJoin(c o) */",
                explanation="Forces hash join ordering",
            )
        ],
    )

    formatted = prompt.format_prompt(
        sql="SELECT * FROM users u JOIN posts p ON u.id = p.user_id;",
        grounding_context="### Schema & Constraints\nTable: users\nTable: posts",
    )

    assert "### Operational Directives" in formatted
    assert "Synthesize valid pg_hint_plan" in formatted
    assert "### Demonstrations" in formatted
    assert "Example 1:" in formatted
    assert "Leading((c o))" in formatted
    assert "### Target SQL Query" in formatted
    assert "SELECT * FROM users u JOIN posts p ON u.id = p.user_id;" in formatted
    assert "### Relational Grounding Context" in formatted
    assert "Table: users" in formatted
    assert "### Optimizer Hints" in formatted


def test_create_default_physical_prompt():
    default_prompt = create_default_physical_prompt()
    assert isinstance(default_prompt, PhysicalPrompt)
    assert len(default_prompt.operational_directives) > 100
    assert "pg_hint_plan" in default_prompt.operational_directives
    assert "Leading" in default_prompt.operational_directives
    assert "HashJoin" in default_prompt.operational_directives
    assert "IndexScan" in default_prompt.operational_directives
    assert len(default_prompt.exemplars) >= 2
