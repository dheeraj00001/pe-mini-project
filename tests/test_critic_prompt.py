import pytest

from sql_query_planning.critic.prompt import (
    SemanticCriticPromptFormatter,
    PhysicalCriticPromptFormatter,
)
from sql_query_planning.generator.models import PromptExemplar, SemanticPrompt
from sql_query_planning.optimizer.models import PhysicalPrompt, PhysicalPromptExemplar


def test_semantic_critic_prompt_formatter():
    target_prompt = SemanticPrompt(
        operational_directives="Generate standard SQL for SQLite and PostgreSQL.",
        exemplars=[
            PromptExemplar(
                question="Find all employees in Sales",
                sql="SELECT * FROM employees WHERE dept = 'Sales';",
            )
        ],
    )
    formatter = SemanticCriticPromptFormatter()
    prompt = formatter.format_prompt(
        question="Find department names with over 10 staff members.",
        schema_context="CREATE TABLE departments (dept_id INT, dept_name TEXT);\nCREATE TABLE employees (emp_id INT, dept_id INT);",
        failed_sql="SELECT dept_name FROM departments JOIN employees ON departments.dept_id = employees.dept_id WHERE count(emp_id) > 10;",
        error_or_diff="PostgreSQL error: aggregate functions are not allowed in WHERE (line 1)",
        target_prompt=target_prompt,
    )

    assert "### Critic Diagnostic Task: Phase 1 (Semantic SQL Generation Failure)" in prompt
    assert "Find department names with over 10 staff members." in prompt
    assert "CREATE TABLE departments" in prompt
    assert "WHERE count(emp_id) > 10" in prompt
    assert "aggregate functions are not allowed in WHERE" in prompt
    assert "Generate standard SQL for SQLite and PostgreSQL." in prompt
    assert "failure_symptom" in prompt
    assert "root_cause_analysis" in prompt
    assert "prompt_deficiency" in prompt
    assert "directional_mutation_directive" in prompt


def test_physical_critic_prompt_formatter():
    target_prompt = PhysicalPrompt(
        operational_directives="Prefer HashJoin for joins with more than two tables.",
        exemplars=[
            PhysicalPromptExemplar(
                sql="SELECT * FROM orders o JOIN lineitem l ON o.order_id = l.order_id;",
                hints="/*+ HashJoin(o l) */",
            )
        ],
    )
    formatter = PhysicalCriticPromptFormatter()
    prompt = formatter.format_prompt(
        sql="SELECT * FROM customer c JOIN orders o ON c.cust_id = o.cust_id;",
        grounding_context="customer: 150000 rows; orders: 1500000 rows; Index on c.cust_id (pk_customer)",
        baseline_plan="Nested Loop (cost=0.42..154.20 rows=10 width=128)",
        actual_plan="Hash Join (cost=4500.00..89200.00 rows=10 width=128)",
        latency_info="Baseline: 15.2 ms, Hinted: 182.4 ms (Speedup: 0.08x, Regression: +167.2 ms)",
        buffer_info="Baseline buffer reads: 42 blocks, Hinted buffer reads: 8900 blocks",
        verification_status="Verified: pg_hint_plan applied HashJoin(c o)",
        target_prompt=target_prompt,
    )

    assert "### Critic Diagnostic Task: Phase 2 (Physical Plan Optimization Regression)" in prompt
    assert "SELECT * FROM customer c JOIN orders o" in prompt
    assert "customer: 150000 rows" in prompt
    assert "Nested Loop (cost=0.42..154.20" in prompt
    assert "Hash Join (cost=4500.00..89200.00" in prompt
    assert "+167.2 ms" in prompt
    assert "8900 blocks" in prompt
    assert "Verified: pg_hint_plan applied HashJoin(c o)" in prompt
    assert "Prefer HashJoin for joins" in prompt
    assert "performance_symptom" in prompt
    assert "root_cause_analysis" in prompt
    assert "prompt_deficiency" in prompt
    assert "directional_mutation_directive" in prompt
