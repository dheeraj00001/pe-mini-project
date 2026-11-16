import math
import pytest
from sql_query_planning.catalog.models import (
    ColumnInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.generator.picard import PicardLevel3LogitFilter


@pytest.fixture
def sample_catalog():
    customers = TableSchema(
        name="customers",
        schema_name="public",
        columns={
            "customer_id": ColumnInfo(name="customer_id", data_type="integer", is_primary_key=True),
            "name": ColumnInfo(name="name", data_type="text"),
            "city": ColumnInfo(name="city", data_type="text"),
        },
        primary_keys=["customer_id"],
    )
    orders = TableSchema(
        name="orders",
        schema_name="public",
        columns={
            "order_id": ColumnInfo(name="order_id", data_type="integer", is_primary_key=True),
            "customer_id": ColumnInfo(name="customer_id", data_type="integer"),
            "amount": ColumnInfo(name="amount", data_type="numeric"),
            "order_date": ColumnInfo(name="order_date", data_type="date"),
        },
        primary_keys=["order_id"],
    )
    return SchemaCatalog(
        schemas=["public"],
        tables={
            "customers": customers,
            "orders": orders,
        },
    )


def test_valid_prefix_acceptance(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)
    is_valid, reason = filter_engine.check_prefix("SELECT customer_id, name FROM customers;")
    assert is_valid is True, f"Expected valid query, got error: {reason}"

    is_valid, _ = filter_engine.check_prefix("SELECT c.name, o.amount FROM customers AS c JOIN orders AS o ON c.customer_id = o.customer_id WHERE o.amount > 100;")
    assert is_valid is True


def test_syntax_rules_enforcement(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)

    # Double keywords
    is_valid, reason = filter_engine.check_prefix("SELECT SELECT")
    assert is_valid is False
    assert "syntax" in (reason or "").lower()

    # Empty SELECT before FROM
    is_valid, reason = filter_engine.check_prefix("SELECT FROM customers")
    assert is_valid is False

    # Backticks disallowed in PostgreSQL ANSI
    is_valid, reason = filter_engine.check_prefix("SELECT `customer_id` FROM customers")
    assert is_valid is False
    assert "backtick" in (reason or "").lower()

    # Mismatched closing parenthesis
    is_valid, reason = filter_engine.check_prefix("SELECT )")
    assert is_valid is False

    # Consecutive commas
    is_valid, reason = filter_engine.check_prefix("SELECT customer_id,, name FROM customers")
    assert is_valid is False


def test_catalog_table_identifier_gating(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)

    # Valid table in catalog
    is_valid, _ = filter_engine.check_prefix("SELECT * FROM customers")
    assert is_valid is True

    # Hallucinated table
    is_valid, reason = filter_engine.check_prefix("SELECT * FROM ghost_table")
    assert is_valid is False
    assert "ghost_table" in (reason or "")

    # Hallucinated table in JOIN
    is_valid, reason = filter_engine.check_prefix("SELECT * FROM customers JOIN phantom_table ON customers.customer_id = phantom_table.id")
    assert is_valid is False
    assert "phantom_table" in (reason or "")

    # Partial valid table prefix
    is_valid, _ = filter_engine.check_prefix("SELECT * FROM cust")
    assert is_valid is True

    # Partial invalid table prefix
    is_valid, reason = filter_engine.check_prefix("SELECT * FROM zzz")
    assert is_valid is False


def test_catalog_column_identifier_gating(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)

    # Completely hallucinated column in SELECT
    is_valid, reason = filter_engine.check_prefix("SELECT imaginary_col FROM customers")
    assert is_valid is False
    assert "imaginary_col" in (reason or "")

    # Column that exists in orders, but only customers is in scope in WHERE
    is_valid, reason = filter_engine.check_prefix("SELECT name FROM customers WHERE amount > 50")
    assert is_valid is False
    assert "amount" in (reason or "")

    # Valid qualified column
    is_valid, _ = filter_engine.check_prefix("SELECT c.name FROM customers AS c WHERE c.city = 'London'")
    assert is_valid is True

    # Column not on the specified alias
    is_valid, reason = filter_engine.check_prefix("SELECT c.amount FROM customers AS c")
    assert is_valid is False
    assert "amount" in (reason or "")

    # Unknown alias
    is_valid, reason = filter_engine.check_prefix("SELECT x.name FROM customers AS c")
    assert is_valid is False
    assert "x" in (reason or "")


def test_logit_masking_with_candidates(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)
    prefix = "SELECT customer_id FROM "
    candidates = ["customers", "ghost_table", "orders", ";", ","]
    raw_logits = [2.5, 3.1, 1.8, 4.0, 0.5]

    masked_logits = filter_engine.filter_logits(prefix, candidates, raw_logits)

    # "customers" and "orders" are valid tables after FROM -> kept
    assert math.isclose(masked_logits[0], 2.5)
    assert math.isclose(masked_logits[2], 1.8)

    # "ghost_table" is hallucinated -> masked to -inf
    assert masked_logits[1] == -float("inf")

    # ";" or "," immediately after FROM without table -> masked to -inf
    assert masked_logits[3] == -float("inf")
    assert masked_logits[4] == -float("inf")


def test_filter_candidate_tokens(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)
    prefix = "SELECT "
    candidates = ["customer_id", "nonexistent_col", "COUNT(", ";"]
    valid_candidates = filter_engine.filter_candidate_tokens(prefix, candidates)

    assert "customer_id" in valid_candidates
    assert "COUNT(" in valid_candidates
    assert "nonexistent_col" not in valid_candidates
    assert ";" not in valid_candidates  # Cannot end query immediately after SELECT


def test_huggingface_logits_processor_interface(sample_catalog):
    import numpy as np

    vocab = {
        0: "SELECT ",
        1: "customer_id",
        2: "fake_col",
        3: " FROM ",
        4: "customers",
        5: ";",
    }

    class MockTokenizer:
        def decode(self, token_ids):
            return "".join(vocab.get(tid, "") for tid in token_ids)

    processor = PicardLevel3LogitFilter(
        catalog=sample_catalog,
        tokenizer=MockTokenizer(),
    )

    # Prefix is "SELECT " (token 0)
    input_ids = [[0]]
    # Raw scores for tokens [0..5]
    scores = np.array([[1.0, 5.0, 5.0, 2.0, 2.0, 1.0]])

    processed_scores = processor(input_ids, scores)

    # Token 1 ("customer_id") is valid -> keeps score
    assert math.isclose(processed_scores[0, 1], 5.0)
    # Token 2 ("fake_col") is invalid -> masked to -inf
    assert processed_scores[0, 2] == -float("inf")
    # Token 5 (";") immediately after SELECT is invalid -> masked to -inf
    assert processed_scores[0, 5] == -float("inf")


def test_group_by_and_aggregates(sample_catalog):
    filter_engine = PicardLevel3LogitFilter(catalog=sample_catalog)

    # Valid query with aggregate and GROUP BY
    query = "SELECT customer_id, COUNT(order_id) FROM orders GROUP BY customer_id HAVING COUNT(order_id) > 2 ORDER BY customer_id DESC;"
    is_valid, reason = filter_engine.check_prefix(query)
    assert is_valid is True, f"Failed: {reason}"

    # Invalid column in GROUP BY
    query_invalid_group = "SELECT customer_id, COUNT(order_id) FROM orders GROUP BY phantom_col;"
    is_valid, reason = filter_engine.check_prefix(query_invalid_group)
    assert is_valid is False
    assert "phantom_col" in (reason or "")

