from __future__ import annotations
from collections import Counter
from datetime import date, datetime
from decimal import Decimal
import itertools
import math
from typing import Any, Iterable, Optional, Sequence, Union
from sql_query_planning.executor.models import QueryResult
from sql_query_planning.generator.models import ExecutionAccuracyResult


class ExecutionAccuracyEvaluator:
    """Evaluates Execution Accuracy (EX) between candidate and gold query results using relational multiset (bag) equality."""

    def __init__(
        self,
        float_tolerance: float = 1e-4,
        allow_column_permutation: bool = True,
        strip_strings: bool = True,
    ):
        self.float_tolerance = float_tolerance
        self.allow_column_permutation = allow_column_permutation
        self.strip_strings = strip_strings
        # Determine rounding digits from float_tolerance (e.g. 1e-4 -> 4)
        if self.float_tolerance > 0:
            self.round_digits = max(1, int(math.ceil(-math.log10(self.float_tolerance))))
        else:
            self.round_digits = 6

    def _canonicalize_value(self, val: Any) -> Any:
        if val is None:
            return None

        # Booleans (check before int because bool is subclass of int in Python)
        if isinstance(val, bool):
            return ("bool", val)

        # Numbers: int, float, Decimal
        if isinstance(val, (int, float, Decimal)):
            try:
                f_val = float(val)
                # Check if practically an integer
                if math.isfinite(f_val) and abs(f_val - round(f_val)) < (self.float_tolerance / 10.0):
                    return ("num", round(f_val))
                return ("num", round(f_val, self.round_digits))
            except (OverflowError, ValueError):
                return ("num", str(val))

        # Dates and datetimes
        if isinstance(val, (datetime, date)):
            return ("date", val.strftime("%Y-%m-%d"))

        # Strings
        if isinstance(val, str):
            s_val = val.strip() if self.strip_strings else val
            # Check if date string
            if len(s_val) >= 10:
                try:
                    dt = datetime.fromisoformat(s_val[:10])
                    return ("date", dt.strftime("%Y-%m-%d"))
                except ValueError:
                    pass
            return ("str", s_val)

        # Fallback
        return ("other", str(val))

    def _canonicalize_row(self, row: Sequence[Any]) -> tuple[Any, ...]:
        return tuple(self._canonicalize_value(v) for v in row)

    def evaluate(
        self,
        candidate: Union[QueryResult, Sequence[Sequence[Any]]],
        gold: Union[QueryResult, Sequence[Sequence[Any]]],
    ) -> ExecutionAccuracyResult:
        """Evaluates whether candidate execution result matches gold execution result."""
        # Check for errors in QueryResult
        if isinstance(candidate, QueryResult):
            if candidate.error:
                return ExecutionAccuracyResult(
                    is_match=False,
                    candidate_row_count=len(candidate.rows),
                    gold_row_count=len(gold.rows) if isinstance(gold, QueryResult) else len(gold),
                    reason=f"Candidate execution failed with error: {candidate.error}",
                )
            cand_rows = candidate.rows
        else:
            cand_rows = list(candidate)

        if isinstance(gold, QueryResult):
            if gold.error:
                return ExecutionAccuracyResult(
                    is_match=False,
                    candidate_row_count=len(cand_rows),
                    gold_row_count=len(gold.rows),
                    reason=f"Gold execution failed with error: {gold.error}",
                )
            gold_rows = gold.rows
        else:
            gold_rows = list(gold)

        cand_len = len(cand_rows)
        gold_len = len(gold_rows)

        if cand_len != gold_len:
            return ExecutionAccuracyResult(
                is_match=False,
                candidate_row_count=cand_len,
                gold_row_count=gold_len,
                reason=f"Row count mismatch: candidate={cand_len}, gold={gold_len}",
            )

        # Empty sets match
        if cand_len == 0 and gold_len == 0:
            return ExecutionAccuracyResult(
                is_match=True,
                candidate_row_count=0,
                gold_row_count=0,
                reason=None,
            )

        # Check column width match
        cand_col_count = len(cand_rows[0])
        gold_col_count = len(gold_rows[0])
        if cand_col_count != gold_col_count:
            return ExecutionAccuracyResult(
                is_match=False,
                candidate_row_count=cand_len,
                gold_row_count=gold_len,
                reason=f"Column count mismatch: candidate has {cand_col_count} columns, gold has {gold_col_count}",
            )

        # Canonicalize rows
        canon_cand = [self._canonicalize_row(r) for r in cand_rows]
        canon_gold = [self._canonicalize_row(r) for r in gold_rows]

        gold_counter = Counter(canon_gold)
        cand_counter = Counter(canon_cand)

        # Direct multiset check
        if cand_counter == gold_counter:
            return ExecutionAccuracyResult(
                is_match=True,
                candidate_row_count=cand_len,
                gold_row_count=gold_len,
                reason=None,
            )

        # Check column permutation if enabled and col_count > 1
        if self.allow_column_permutation and cand_col_count > 1 and cand_col_count <= 6:
            for perm in itertools.permutations(range(cand_col_count)):
                if perm == tuple(range(cand_col_count)):
                    continue
                permuted_cand = [tuple(row[i] for i in perm) for row in canon_cand]
                if Counter(permuted_cand) == gold_counter:
                    return ExecutionAccuracyResult(
                        is_match=True,
                        candidate_row_count=cand_len,
                        gold_row_count=gold_len,
                        reason="Match under column permutation",
                    )

        # If not matching, compute difference for diagnostics
        missing_in_cand = gold_counter - cand_counter
        extra_in_cand = cand_counter - gold_counter

        diff_summary = {
            "missing_sample": [k for k in list(missing_in_cand.keys())[:3]],
            "extra_sample": [k for k in list(extra_in_cand.keys())[:3]],
        }

        return ExecutionAccuracyResult(
            is_match=False,
            candidate_row_count=cand_len,
            gold_row_count=gold_len,
            reason=f"Multiset difference: missing {sum(missing_in_cand.values())} row(s), extra {sum(extra_in_cand.values())} row(s)",
            multiset_differences=diff_summary,
        )
