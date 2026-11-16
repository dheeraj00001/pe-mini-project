from datetime import date, datetime
from decimal import Decimal
import pytest
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.generator.accuracy import ExecutionAccuracyEvaluator


def test_empty_results_match():
    evaluator = ExecutionAccuracyEvaluator()
    res1 = QueryResult(columns=["id", "name"], rows=[])
    res2 = QueryResult(columns=["id", "name"], rows=[])
    eval_res = evaluator.evaluate(res1, res2)
    assert eval_res.is_match is True
    assert eval_res.candidate_row_count == 0
    assert eval_res.gold_row_count == 0


def test_row_count_mismatch_fails():
    evaluator = ExecutionAccuracyEvaluator()
    cand = QueryResult(columns=["id"], rows=[(1,), (2,)])
    gold = QueryResult(columns=["id"], rows=[(1,)])
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is False
    assert "Row count mismatch" in (eval_res.reason or "")
    assert eval_res.candidate_row_count == 2
    assert eval_res.gold_row_count == 1


def test_multiset_bag_equality_order_invariance():
    evaluator = ExecutionAccuracyEvaluator()
    cand = [(1, "Alice"), (2, "Bob"), (3, "Charlie")]
    gold = [(3, "Charlie"), (1, "Alice"), (2, "Bob")]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is True


def test_multiset_multiplicity_mismatch():
    evaluator = ExecutionAccuracyEvaluator()
    cand = [(1, "Alice"), (1, "Alice"), (2, "Bob")]
    gold = [(1, "Alice"), (2, "Bob"), (2, "Bob")]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is False
    assert "Multiset difference" in (eval_res.reason or "")


def test_numeric_type_coercion():
    evaluator = ExecutionAccuracyEvaluator()
    # int vs float vs Decimal
    cand = [(1, 10.0, Decimal("25.50"))]
    gold = [(1.0, 10, 25.5)]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is True


def test_float_epsilon_tolerance():
    evaluator = ExecutionAccuracyEvaluator(float_tolerance=1e-4)
    cand = [(0.3333333,)]
    gold = [(0.3333334,)]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is True


def test_none_null_handling():
    evaluator = ExecutionAccuracyEvaluator()
    cand = [(1, None), (2, "Value")]
    gold = [(2, "Value"), (1, None)]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is True

    # None vs non-null
    cand2 = [(1, "null")]
    gold2 = [(1, None)]
    eval_res2 = evaluator.evaluate(cand2, gold2)
    assert eval_res2.is_match is False


def test_date_coercion():
    evaluator = ExecutionAccuracyEvaluator()
    cand = [("2023-05-15", 42)]
    gold = [(date(2023, 5, 15), 42)]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is True


def test_query_result_execution_error_fails():
    evaluator = ExecutionAccuracyEvaluator()
    cand = QueryResult(columns=[], rows=[], error="syntax error at or near 'FORM'")
    gold = QueryResult(columns=["name"], rows=[("Alice",)])
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is False
    assert "error" in (eval_res.reason or "").lower()


def test_column_permutation_matching():
    evaluator = ExecutionAccuracyEvaluator(allow_column_permutation=True)
    # Cand has columns (name, age), gold has (age, name)
    cand = [("Alice", 25), ("Bob", 30)]
    gold = [(25, "Alice"), (30, "Bob")]
    eval_res = evaluator.evaluate(cand, gold)
    assert eval_res.is_match is True
