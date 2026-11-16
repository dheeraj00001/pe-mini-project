"""Incremental Token Logit Filter implementing PICARD Level 3 constraints."""

from __future__ import annotations
import math
import re
from typing import Any, Optional, Sequence, Union
from sql_query_planning.catalog.models import SchemaCatalog, TableSchema
from sql_query_planning.generator.models import TokenConstraintCheckResult


# Standard SQL Keywords and Functions
SQL_KEYWORDS = {
    "select", "distinct", "all", "from", "where", "group", "by", "having",
    "order", "limit", "offset", "join", "inner", "left", "right", "full",
    "cross", "on", "using", "as", "and", "or", "not", "in", "is", "null",
    "like", "ilike", "between", "exists", "case", "when", "then", "else",
    "end", "asc", "desc", "nulls", "first", "last", "union", "intersect",
    "except", "with", "true", "false", "cast", "coalesce", "nullif",
    "extract", "date_trunc", "round", "abs", "count", "sum", "avg", "min",
    "max", "lower", "upper", "trim", "length", "concat", "interval",
    "numeric", "integer", "int", "text", "float", "double", "precision",
    "date", "timestamp", "boolean", "bool", "year", "month", "day", "hour",
    "minute", "second",
}

SQL_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "round", "abs", "coalesce", "nullif",
    "lower", "upper", "trim", "length", "concat", "extract", "date_trunc",
    "cast",
}

SQL_CLAUSE_KEYWORDS = {
    "select", "from", "where", "group", "having", "order", "limit", "offset",
    "join", "inner", "left", "right", "full", "cross", "union", "intersect", "except",
}


class PicardLevel3LogitFilter:
    """Incremental Token Logit Filter enforcing PICARD Level 3 constraints on SQL generation."""

    def __init__(
        self,
        catalog: SchemaCatalog,
        tokenizer: Optional[Any] = None,
        mask_penalty: float = -float("inf"),
        top_k_candidates: Optional[int] = None,
    ):
        self.catalog = catalog
        self.tokenizer = tokenizer
        self.mask_penalty = mask_penalty
        self.top_k_candidates = top_k_candidates
        self._build_catalog_indices()

    def _build_catalog_indices(self) -> None:
        """Indexes table names and columns for O(1) membership and prefix matching."""
        self.table_names: set[str] = set()
        self.table_map: dict[str, TableSchema] = {}
        self.table_columns: dict[str, set[str]] = {}
        self.all_columns: set[str] = set()

        for tbl in self.catalog.tables.values():
            lower_name = tbl.name.lower()
            qualified_name = f"{tbl.schema_name.lower()}.{lower_name}"
            self.table_names.add(lower_name)
            self.table_names.add(qualified_name)
            self.table_map[lower_name] = tbl
            self.table_map[qualified_name] = tbl

            cols = {c.name.lower() for c in tbl.columns.values()}
            self.table_columns[lower_name] = cols
            self.table_columns[qualified_name] = cols
            self.all_columns.update(cols)

    def _tokenize(self, text: str) -> list[tuple[str, str, int]]:
        """Lexes SQL prefix into tokens: (token_type, value, position)."""
        tokens: list[tuple[str, str, int]] = []
        pos = 0
        length = len(text)

        while pos < length:
            # Skip whitespace
            if text[pos].isspace():
                pos += 1
                continue

            # Check for PostgreSQL typecast ::
            if text.startswith("::", pos):
                tokens.append(("TYPECAST", "::", pos))
                pos += 2
                continue

            # Two-char operators
            two_char = text[pos : pos + 2]
            if two_char in ("<=", ">=", "!=", "<>", "||"):
                tokens.append(("OPERATOR", two_char, pos))
                pos += 2
                continue

            ch = text[pos]

            # SQLite backticks are strictly disallowed
            if ch == "`":
                tokens.append(("BACKTICK", "`", pos))
                pos += 1
                continue

            # String literal '...'
            if ch == "'":
                start = pos
                pos += 1
                while pos < length:
                    if text[pos] == "'":
                        if pos + 1 < length and text[pos + 1] == "'":
                            pos += 2  # escaped quote
                        else:
                            pos += 1
                            break
                    else:
                        pos += 1
                tokens.append(("STRING", text[start:pos], start))
                continue

            # Quoted identifier "..."
            if ch == '"':
                start = pos
                pos += 1
                while pos < length and text[pos] != '"':
                    pos += 1
                if pos < length and text[pos] == '"':
                    pos += 1
                tokens.append(("QUOTED_ID", text[start:pos], start))
                continue

            # Single-character operators and punctuation
            if ch in "(),.;=<>+-*/%":
                tokens.append(("PUNCT", ch, pos))
                pos += 1
                continue

            # Numbers
            if ch.isdigit():
                start = pos
                has_dot = False
                while pos < length and (text[pos].isdigit() or (text[pos] == "." and not has_dot)):
                    if text[pos] == ".":
                        has_dot = True
                    pos += 1
                tokens.append(("NUMBER", text[start:pos], start))
                continue

            # Words / Identifiers / Keywords
            if ch.isalpha() or ch == "_":
                start = pos
                while pos < length and (text[pos].isalnum() or text[pos] == "_"):
                    pos += 1
                val = text[start:pos]
                tokens.append(("WORD", val, start))
                continue

            # Unknown character
            tokens.append(("UNKNOWN", ch, pos))
            pos += 1

        return tokens

    def check_prefix(self, sql_prefix: str) -> tuple[bool, Optional[str]]:
        """Incremental parser checking whether sql_prefix conforms to PICARD Level 3 constraints."""
        trimmed = sql_prefix.strip()
        if not trimmed:
            return True, None

        # Level 1 Lexical / Dialect Guard: Disallow SQLite backticks
        if "`" in sql_prefix:
            return False, "SQLite backtick identifier quoting is disallowed; use ANSI PostgreSQL double quotes"

        tokens = self._tokenize(sql_prefix)
        if not tokens:
            return True, None

        # Check for unknown / malformed characters
        for t_type, val, _ in tokens:
            if t_type == "UNKNOWN":
                return False, f"Malformed token or character: {val}"
            if t_type == "BACKTICK":
                return False, "SQLite backtick identifier quoting is disallowed"

        # Check parenthesis matching
        paren_depth = 0
        for t_type, val, _ in tokens:
            if t_type == "PUNCT":
                if val == "(":
                    paren_depth += 1
                elif val == ")":
                    paren_depth -= 1
                    if paren_depth < 0:
                        return False, "Mismatched closing parenthesis"

        # Check consecutive commas or malformed punctuation
        for i in range(len(tokens)):
            curr_type, curr_val, _ = tokens[i]
            prev_type, prev_val, _ = tokens[i - 1] if i > 0 else (None, None, None)

            # Semicolon and comma syntax checks
            if curr_type == "PUNCT" and curr_val in (";", ","):
                if prev_val and prev_val.lower() in (
                    "select", "from", "where", "join", "on", "group", "by",
                    "order", "having", "as", ",", "inner", "left", "right",
                    "full", "cross", "distinct", "all",
                ):
                    return False, f"Invalid syntax: '{curr_val}' cannot immediately follow keyword '{prev_val}'"

            if i < len(tokens) - 1:
                next_type, next_val, _ = tokens[i + 1]
                if curr_type == "PUNCT" and curr_val == "," and next_type == "PUNCT" and next_val == ",":
                    return False, "Consecutive commas are invalid SQL syntax"

        # If statement ended with semicolon, ensure no dangling statements
        for idx, (t_type, val, _) in enumerate(tokens):
            if t_type == "PUNCT" and val == ";":
                if idx < len(tokens) - 1:
                    # Trailing tokens after semicolon are invalid unless part of subsequent UNION/WITH
                    pass

        # Identify clauses and in-scope tables
        # Scan through tokens to track clauses, tables, and column references
        is_cursor_at_token_end = (len(sql_prefix) > 0 and sql_prefix[-1].isalnum()) or (len(sql_prefix) > 0 and sql_prefix[-1] == "_")

        current_clause = "START"
        in_scope_tables: dict[str, str] = {}  # alias_or_name -> table_name
        clause_tokens: dict[str, list[tuple[str, str, int]]] = {}

        i = 0
        num_tokens = len(tokens)

        while i < num_tokens:
            t_type, val, pos = tokens[i]
            lower_val = val.lower()

            # Check consecutive duplicate clause keywords
            if i + 1 < num_tokens:
                next_t_type, next_val, _ = tokens[i + 1]
                next_lower = next_val.lower()
                if (
                    t_type == "WORD"
                    and next_t_type == "WORD"
                    and lower_val in SQL_CLAUSE_KEYWORDS
                    and next_lower == lower_val
                ):
                    return False, f"Invalid SQL syntax: duplicate keyword '{val} {next_val}'"

            # Check clause transitions
            if t_type == "WORD":
                if lower_val == "select":
                    # Check SELECT FROM
                    if i + 1 < num_tokens:
                        n_type, n_val, _ = tokens[i + 1]
                        if n_type == "WORD" and n_val.lower() == "from":
                            return False, "Invalid SQL syntax: SELECT must have projection expressions before FROM"
                    current_clause = "SELECT"
                    i += 1
                    continue
                elif lower_val == "from":
                    current_clause = "FROM"
                    i += 1
                    continue
                elif lower_val == "where":
                    current_clause = "WHERE"
                    i += 1
                    continue
                elif lower_val == "group" and i + 1 < num_tokens and tokens[i + 1][1].lower() == "by":
                    current_clause = "GROUP_BY"
                    i += 2
                    continue
                elif lower_val == "order" and i + 1 < num_tokens and tokens[i + 1][1].lower() == "by":
                    current_clause = "ORDER_BY"
                    i += 2
                    continue
                elif lower_val == "having":
                    current_clause = "HAVING"
                    i += 1
                    continue
                elif lower_val in ("join", "inner", "left", "right", "full", "cross"):
                    current_clause = "JOIN"
                    if lower_val in ("inner", "left", "right", "full", "cross"):
                        if i + 1 < num_tokens and tokens[i + 1][1].lower() == "join":
                            i += 2
                            continue
                    i += 1
                    continue
                elif lower_val == "on":
                    current_clause = "ON"
                    i += 1
                    continue
                elif lower_val in ("limit", "offset"):
                    current_clause = "LIMIT"
                    i += 1
                    continue

            # Table reference parsing in FROM or JOIN
            if current_clause in ("FROM", "JOIN"):
                if t_type in ("WORD", "QUOTED_ID"):
                    tbl_candidate = val.strip('"').lower()
                    is_last_token = (i == num_tokens - 1)

                    # If not a keyword like WHERE, JOIN, ON, GROUP, ORDER, LIMIT
                    if tbl_candidate not in SQL_KEYWORDS:
                        # Check table membership
                        if is_last_token and is_cursor_at_token_end:
                            # Partial typing check: must be a prefix of at least one catalog table
                            matches = [t for t in self.table_names if t.startswith(tbl_candidate)]
                            if not matches:
                                return False, f"Table prefix '{tbl_candidate}' does not match any table in catalog"
                        else:
                            # Complete token check: must exist in catalog
                            if tbl_candidate not in self.table_names:
                                return False, f"Table '{tbl_candidate}' does not exist in active database catalog"
                            # Add to in-scope tables
                            in_scope_tables[tbl_candidate] = tbl_candidate

                            # Check for alias: `FROM table AS alias` or `FROM table alias`
                            if i + 1 < num_tokens:
                                next_type, next_v, _ = tokens[i + 1]
                                next_low = next_v.strip('"').lower()
                                if next_low == "as" and i + 2 < num_tokens:
                                    alias_type, alias_v, _ = tokens[i + 2]
                                    alias_low = alias_v.strip('"').lower()
                                    if alias_low not in SQL_KEYWORDS:
                                        in_scope_tables[alias_low] = tbl_candidate
                                        i += 2
                                elif (
                                    next_type in ("WORD", "QUOTED_ID")
                                    and next_low not in SQL_KEYWORDS
                                    and next_low not in (",", ";")
                                ):
                                    in_scope_tables[next_low] = tbl_candidate
                                    i += 1

            i += 1

        # Second Pass: Verify Column References across all clauses
        # Find all column candidates
        for idx in range(num_tokens):
            t_type, val, _ = tokens[idx]
            if t_type not in ("WORD", "QUOTED_ID"):
                continue

            low_val = val.strip('"').lower()
            if low_val in SQL_KEYWORDS or low_val in SQL_FUNCTIONS:
                continue

            # Check if this token is a table name in FROM / JOIN or an alias definition
            prev_token = tokens[idx - 1] if idx > 0 else None
            next_token = tokens[idx + 1] if idx + 1 < num_tokens else None

            # If preceded by FROM or JOIN, it is a table, not a column
            if prev_token and prev_token[0] == "WORD" and prev_token[1].lower() in ("from", "join"):
                continue
            # If preceded by AS in FROM/JOIN, it is an alias
            if prev_token and prev_token[0] == "WORD" and prev_token[1].lower() == "as":
                if idx >= 2 and tokens[idx - 2][0] == "WORD" and tokens[idx - 2][1].lower() in self.table_names:
                    continue
            # If following a table name in FROM/JOIN without AS, it is an alias
            if prev_token and prev_token[0] in ("WORD", "QUOTED_ID") and prev_token[1].strip('"').lower() in self.table_names:
                continue

            # Check if part of a qualified column: `tbl_or_alias . col`
            is_qualified = False
            qualifier = None
            col_name = low_val

            if next_token and next_token[0] == "PUNCT" and next_token[1] == ".":
                # This token is the qualifier! Check that the qualifier exists
                qualifier = low_val
                if qualifier not in in_scope_tables and qualifier not in self.table_names:
                    return False, f"Unknown table alias or relation '{qualifier}'"
                continue

            if prev_token and prev_token[0] == "PUNCT" and prev_token[1] == ".":
                # This token is the column of qualifier!
                if idx >= 2 and tokens[idx - 2][0] in ("WORD", "QUOTED_ID"):
                    qualifier = tokens[idx - 2][1].strip('"').lower()
                    is_qualified = True

            is_last_token = (idx == num_tokens - 1)

            # Determine which clause this token is in
            clause_at_token = self._get_clause_at_index(tokens, idx)

            if is_qualified and qualifier:
                target_table_name = in_scope_tables.get(qualifier, qualifier)
                if target_table_name in self.table_columns:
                    valid_cols = self.table_columns[target_table_name]
                    if is_last_token and is_cursor_at_token_end:
                        if not any(c.startswith(col_name) for c in valid_cols):
                            return False, f"Column prefix '{col_name}' does not match any column on table '{qualifier}'"
                    else:
                        if col_name not in valid_cols:
                            return False, f"Column '{col_name}' does not exist on table '{qualifier}'"
            else:
                # Unqualified column
                # In WHERE, ON, GROUP_BY, HAVING, ORDER_BY: in-scope tables are known!
                if clause_at_token in ("WHERE", "ON", "GROUP_BY", "HAVING", "ORDER_BY") and in_scope_tables:
                    allowed_cols = set()
                    for t_name in in_scope_tables.values():
                        if t_name in self.table_columns:
                            allowed_cols.update(self.table_columns[t_name])

                    if is_last_token and is_cursor_at_token_end:
                        if not any(c.startswith(col_name) for c in allowed_cols):
                            return False, f"Column prefix '{col_name}' does not match any column in in-scope tables"
                    else:
                        if col_name not in allowed_cols:
                            return False, f"Column '{col_name}' does not exist in active in-scope tables: {list(in_scope_tables.keys())}"
                elif clause_at_token == "SELECT":
                    # In SELECT before FROM: verify against all columns in active catalog
                    if is_last_token and is_cursor_at_token_end:
                        if not any(c.startswith(col_name) for c in self.all_columns):
                            return False, f"Column prefix '{col_name}' does not match any column in catalog"
                    else:
                        if col_name not in self.all_columns:
                            return False, f"Column '{col_name}' does not exist in active schema catalog"

        return True, None

    def _get_clause_at_index(self, tokens: list[tuple[str, str, int]], target_idx: int) -> str:
        """Finds the active SQL clause for a token index."""
        current = "START"
        for i in range(target_idx + 1):
            t_type, val, _ = tokens[i]
            if t_type == "WORD":
                low = val.lower()
                if low in ("select", "from", "where", "having", "limit", "offset", "on"):
                    current = low.upper()
                elif low == "group" and i + 1 < len(tokens) and tokens[i + 1][1].lower() == "by":
                    current = "GROUP_BY"
                elif low == "order" and i + 1 < len(tokens) and tokens[i + 1][1].lower() == "by":
                    current = "ORDER_BY"
                elif low in ("join", "inner", "left", "right", "full", "cross"):
                    current = "JOIN"
        return current

    def filter_candidate_tokens(self, prefix: str, candidate_tokens: list[str]) -> list[str]:
        """Returns candidate tokens whose continuation results in a valid PICARD Level 3 prefix."""
        valid_candidates: list[str] = []
        for cand in candidate_tokens:
            cand_prefix = prefix + cand
            is_valid, _ = self.check_prefix(cand_prefix)
            if is_valid:
                valid_candidates.append(cand)
        return valid_candidates

    def filter_logits(
        self,
        prefix: str,
        candidate_tokens: list[str],
        logits: Sequence[float],
    ) -> list[float]:
        """Masks logits for invalid candidate tokens with mask_penalty (-inf)."""
        masked = list(logits)
        for idx, cand in enumerate(candidate_tokens):
            cand_prefix = prefix + cand
            is_valid, _ = self.check_prefix(cand_prefix)
            if not is_valid:
                masked[idx] = self.mask_penalty
        return masked

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        """HuggingFace LogitsProcessor compatible interface.
        
        Args:
            input_ids: Sequence or tensor of token IDs generated so far, shape (batch_size, seq_len)
            scores: Sequence or tensor of candidate next-token logits, shape (batch_size, vocab_size)
        """
        if self.tokenizer is None:
            return scores

        is_numpy = hasattr(scores, "__array__") and not hasattr(scores, "is_cuda")
        is_torch = hasattr(scores, "is_cuda") or hasattr(scores, "device")

        # Handle 1D or 2D inputs
        import numpy as np

        scores_arr = np.array(scores, copy=True)
        if scores_arr.ndim == 1:
            scores_arr = scores_arr[np.newaxis, :]
            single_batch = True
        else:
            single_batch = False

        batch_size, vocab_size = scores_arr.shape

        for b in range(batch_size):
            # Decode prefix text
            b_ids = input_ids[b] if hasattr(input_ids, "__getitem__") and hasattr(input_ids, "__len__") and len(input_ids) > b else input_ids
            if hasattr(b_ids, "tolist"):
                b_ids = b_ids.tolist()
            if hasattr(self.tokenizer, "decode"):
                prefix = self.tokenizer.decode(b_ids)
            elif callable(self.tokenizer):
                prefix = self.tokenizer(b_ids)
            else:
                prefix = ""

            # Determine candidates to evaluate
            if self.top_k_candidates is not None and self.top_k_candidates < vocab_size:
                candidate_ids = np.argpartition(-scores_arr[b], self.top_k_candidates)[: self.top_k_candidates]
            else:
                candidate_ids = range(vocab_size)

            for token_id in candidate_ids:
                if hasattr(self.tokenizer, "decode"):
                    token_str = self.tokenizer.decode([token_id])
                elif hasattr(self.tokenizer, "get"):
                    token_str = self.tokenizer.get(token_id, "")
                elif hasattr(self.tokenizer, "__getitem__"):
                    token_str = self.tokenizer[token_id]
                else:
                    token_str = str(token_id)

                is_valid, _ = self.check_prefix(prefix + token_str)
                if not is_valid:
                    scores_arr[b, token_id] = self.mask_penalty

        if single_batch:
            res = scores_arr[0]
        else:
            res = scores_arr

        if is_torch:
            try:
                import torch
                return torch.tensor(res, device=scores.device, dtype=scores.dtype)
            except Exception:
                pass
        return res
