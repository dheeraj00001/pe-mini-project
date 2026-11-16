"""Pre-Execution Hint Validator for pg_hint_plan syntax, table aliases, and index catalog."""

from __future__ import annotations
import re
from typing import Any, Optional, Union
from sql_query_planning.catalog.models import SchemaCatalog, TableSchema
from sql_query_planning.optimizer.models import (
    HintValidationResult,
    ParsedHint,
)

SQL_KEYWORDS = {
    "select", "from", "where", "group", "by", "having", "order", "limit",
    "offset", "join", "inner", "left", "right", "full", "cross", "on", "using",
    "as", "and", "or", "not", "in", "is", "null", "union", "intersect",
    "except", "with", "case", "when", "then", "else", "end", "distinct",
    "all", "natural", "set", "into", "values", "update", "delete",
}

KNOWN_HINT_TYPES = {
    # Join Order
    "leading",
    # Join Methods
    "hashjoin", "nohashjoin",
    "mergejoin", "nomergejoin",
    "nestloop", "nonestloop",
    # Scan Methods
    "seqscan", "noseqscan",
    "indexscan", "noindexscan",
    "indexonlyscan", "noindexonlyscan",
    "bitmapscan", "nobitmapscan",
    "tidscan", "notidscan",
    # Other standard pg_hint_plan directives
    "rows", "set", "parallel",
}

CANONICAL_HINT_NAMES = {
    "leading": "Leading",
    "hashjoin": "HashJoin",
    "nohashjoin": "NoHashJoin",
    "mergejoin": "MergeJoin",
    "nomergejoin": "NoMergeJoin",
    "nestloop": "NestLoop",
    "nonestloop": "NoNestLoop",
    "seqscan": "SeqScan",
    "noseqscan": "NoSeqScan",
    "indexscan": "IndexScan",
    "noindexscan": "NoIndexScan",
    "indexonlyscan": "IndexOnlyScan",
    "noindexonlyscan": "NoIndexOnlyScan",
    "bitmapscan": "BitmapScan",
    "nobitmapscan": "NoBitmapScan",
    "tidscan": "TidScan",
    "notidscan": "NoTidScan",
    "rows": "Rows",
    "set": "Set",
    "parallel": "Parallel",
}


class PreExecutionHintValidator:
    """Validates pg_hint_plan syntax, target query table aliases, and catalog index existence."""

    @staticmethod
    def extract_sql_aliases(sql: str) -> dict[str, str]:
        """Extracts table aliases from SQL AST. Returns alias -> table_name (all lowercase).

        If a table is not aliased, its table name is treated as its alias.
        """
        alias_map, _ = PreExecutionHintValidator.extract_table_alias_mappings(sql)
        return alias_map

    @staticmethod
    def extract_table_alias_mappings(sql: str) -> tuple[dict[str, str], dict[str, str]]:
        """Extracts both (alias -> table) and (table -> explicit_alias) from the SQL query."""
        alias_to_table: dict[str, str] = {}
        table_to_explicit_alias: dict[str, str] = {}

        # Remove string literals and comments to avoid false matches
        cleaned = re.sub(r"'[^']*'", "''", sql)
        cleaned = re.sub(r"--[^\n]*", "", cleaned)
        cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)

        # Tokenize by words and punctuation
        tokens = re.findall(r'[a-zA-Z0-9_"]+|[(),;]', cleaned)
        i = 0
        n = len(tokens)

        in_from = False
        in_join = False

        while i < n:
            tok = tokens[i]
            low = tok.lower().strip('"')

            if low in ("select", "where", "group", "having", "order", "limit", "offset", "union", "intersect", "except"):
                in_from = False
                in_join = False
                i += 1
                continue

            if low == "from":
                in_from = True
                in_join = False
                i += 1
                continue

            if low == "join" or (low in ("inner", "left", "right", "full", "cross") and i + 1 < n and tokens[i + 1].lower() == "join"):
                in_join = True
                in_from = False
                if low != "join":
                    i += 2
                else:
                    i += 1
                continue

            if in_from or in_join:
                if low in ("(", ")", ",", ";", "on", "using"):
                    if low in ("on", "using"):
                        in_join = False
                    i += 1
                    continue

                if low not in SQL_KEYWORDS:
                    # Table name (possibly schema-qualified)
                    table_candidate = low.split(".")[-1]
                    table_raw = tok.split(".")[-1].strip('"')

                    # Check next token for alias
                    has_alias = False
                    explicit_alias: Optional[str] = None

                    if i + 1 < n:
                        next_tok = tokens[i + 1]
                        next_low = next_tok.lower().strip('"')

                        if next_low == "as" and i + 2 < n:
                            alias_tok = tokens[i + 2]
                            alias_low = alias_tok.lower().strip('"')
                            if alias_low not in SQL_KEYWORDS and alias_low not in ("(", ")", ",", ";"):
                                has_alias = True
                                explicit_alias = alias_low
                                i += 2
                        elif (
                            next_low not in SQL_KEYWORDS
                            and next_low not in ("(", ")", ",", ";", "on", "using", "where", "join")
                        ):
                            has_alias = True
                            explicit_alias = next_low
                            i += 1

                    if has_alias and explicit_alias:
                        alias_to_table[explicit_alias] = table_candidate
                        table_to_explicit_alias[table_candidate] = explicit_alias
                    else:
                        alias_to_table[table_candidate] = table_candidate

                    if in_join:
                        in_join = False

            i += 1

        return alias_to_table, table_to_explicit_alias

    @staticmethod
    def _parse_nested_list(tokens: list[str]) -> Any:
        """Parses nested parenthesized tokens into a nested Python list."""
        stack: list[list[Any]] = [[]]
        for t in tokens:
            if t == "(":
                new_list: list[Any] = []
                stack[-1].append(new_list)
                stack.append(new_list)
            elif t == ")":
                if len(stack) > 1:
                    stack.pop()
            else:
                stack[-1].append(t)
        return stack[0]

    @classmethod
    def parse_hint_string(cls, hint_text: str) -> tuple[list[ParsedHint], list[str]]:
        """Parses a pg_hint_plan string or /*+ ... */ block into individual ParsedHint items and syntax errors."""
        parsed_hints: list[ParsedHint] = []
        syntax_errors: list[str] = []

        cleaned = hint_text.strip()
        if not cleaned:
            return parsed_hints, syntax_errors

        # Extract content between /*+ and */ if present
        if "/*+" in cleaned:
            if "*/" not in cleaned:
                syntax_errors.append("Unclosed hint comment block: missing '*/'")
                return parsed_hints, syntax_errors
            match = re.search(r"/\*\+\s*(.*?)\s*\*/", cleaned, re.DOTALL)
            if match:
                content = match.group(1).strip()
            else:
                content = cleaned
        else:
            # Strip plain comments or borders if any
            content = re.sub(r"^/\*|\*/$", "", cleaned).strip()

        # Check overall parenthesis balance
        if content.count("(") != content.count(")"):
            syntax_errors.append("Unbalanced parentheses in hint block")
            return parsed_hints, syntax_errors

        # Parse hint directives: Name(...)
        pos = 0
        n = len(content)

        while pos < n:
            # Skip whitespace and commas
            while pos < n and (content[pos].isspace() or content[pos] == ","):
                pos += 1
            if pos >= n:
                break

            # Find directive name
            name_start = pos
            while pos < n and (content[pos].isalnum() or content[pos] == "_"):
                pos += 1
            hint_name = content[name_start:pos].strip()

            if not hint_name:
                pos += 1
                continue

            # Must be followed by '('
            while pos < n and content[pos].isspace():
                pos += 1

            if pos >= n or content[pos] != "(":
                syntax_errors.append(f"Expected '(' after hint name '{hint_name}'")
                break

            # Extract arguments inside matching '(...)'
            pos += 1  # Skip opening '('
            paren_depth = 1
            args_start = pos

            while pos < n and paren_depth > 0:
                if content[pos] == "(":
                    paren_depth += 1
                elif content[pos] == ")":
                    paren_depth -= 1
                pos += 1

            if paren_depth != 0:
                syntax_errors.append(f"Mismatched parentheses in hint '{hint_name}'")
                break

            args_str = content[args_start : pos - 1].strip()
            raw_hint = f"{hint_name}({args_str})"

            # Validate directive name
            low_name = hint_name.lower()
            if low_name not in KNOWN_HINT_TYPES:
                syntax_errors.append(f"Unknown hint directive '{hint_name}'")
                continue

            canonical_name = CANONICAL_HINT_NAMES.get(low_name, hint_name)
            is_negative = low_name.startswith("no")

            if not args_str:
                syntax_errors.append(f"Hint directive '{hint_name}' requires at least one argument")
                continue

            # Parse arguments
            if low_name == "leading":
                # Leading can have nested parentheses: Leading((e d)) or Leading(e d)
                token_pattern = re.findall(r"\(|\)|[a-zA-Z0-9_]+", args_str)
                all_tables = [t for t in token_pattern if t not in ("(", ")")]
                nested_tree = cls._parse_nested_list(token_pattern)
                parsed_hints.append(
                    ParsedHint(
                        hint_type=canonical_name,
                        raw_text=raw_hint,
                        is_negative=is_negative,
                        tables=all_tables,
                        indexes=[],
                        join_order=nested_tree,
                    )
                )
            elif low_name in ("hashjoin", "nohashjoin", "mergejoin", "nomergejoin", "nestloop", "nonestloop"):
                arg_tokens = re.findall(r"[a-zA-Z0-9_]+", args_str)
                parsed_hints.append(
                    ParsedHint(
                        hint_type=canonical_name,
                        raw_text=raw_hint,
                        is_negative=is_negative,
                        tables=arg_tokens,
                        indexes=[],
                        join_order=None,
                    )
                )
            elif low_name in (
                "indexscan", "noindexscan", "indexonlyscan", "noindexonlyscan",
                "bitmapscan", "nobitmapscan",
            ):
                arg_tokens = re.findall(r"[a-zA-Z0-9_]+", args_str)
                tables = [arg_tokens[0]] if arg_tokens else []
                indexes = arg_tokens[1:] if len(arg_tokens) > 1 else []
                parsed_hints.append(
                    ParsedHint(
                        hint_type=canonical_name,
                        raw_text=raw_hint,
                        is_negative=is_negative,
                        tables=tables,
                        indexes=indexes,
                        join_order=None,
                    )
                )
            elif low_name in ("seqscan", "noseqscan", "tidscan", "notidscan"):
                arg_tokens = re.findall(r"[a-zA-Z0-9_]+", args_str)
                parsed_hints.append(
                    ParsedHint(
                        hint_type=canonical_name,
                        raw_text=raw_hint,
                        is_negative=is_negative,
                        tables=arg_tokens,
                        indexes=[],
                        join_order=None,
                    )
                )
            else:
                # Other directives
                arg_tokens = re.findall(r"[a-zA-Z0-9_]+", args_str)
                parsed_hints.append(
                    ParsedHint(
                        hint_type=canonical_name,
                        raw_text=raw_hint,
                        is_negative=is_negative,
                        tables=arg_tokens,
                        indexes=[],
                        join_order=None,
                    )
                )

        return parsed_hints, syntax_errors

    @classmethod
    def validate(
        cls,
        hint_text: str,
        sql: str,
        catalog: Optional[SchemaCatalog] = None,
    ) -> HintValidationResult:
        """Validates pg_hint_plan candidate text against query AST aliases and catalog index metadata."""
        parsed_hints, syntax_errors = cls.parse_hint_string(hint_text)

        diagnostic_errors: list[str] = list(syntax_errors)
        invalid_aliases: list[str] = []
        invalid_indexes: list[str] = []

        if syntax_errors:
            return HintValidationResult(
                is_valid=False,
                parsed_hints=parsed_hints,
                diagnostic_errors=diagnostic_errors,
                invalid_aliases=invalid_aliases,
                invalid_indexes=invalid_indexes,
                syntax_errors=syntax_errors,
            )

        if not parsed_hints:
            diagnostic_errors.append("Empty or missing optimizer hint directives")
            return HintValidationResult(
                is_valid=False,
                parsed_hints=parsed_hints,
                diagnostic_errors=diagnostic_errors,
                invalid_aliases=invalid_aliases,
                invalid_indexes=invalid_indexes,
                syntax_errors=syntax_errors,
            )

        alias_to_table, table_to_explicit_alias = cls.extract_table_alias_mappings(sql)
        valid_aliases = set(alias_to_table.keys())

        for hint in parsed_hints:
            # Check table aliases
            for tbl in hint.tables:
                low_tbl = tbl.lower()
                if low_tbl not in valid_aliases:
                    if low_tbl in table_to_explicit_alias:
                        exp_alias = table_to_explicit_alias[low_tbl]
                        err = (
                            f"Table '{tbl}' was aliased as '{exp_alias}' in query; "
                            f"hints must reference alias '{exp_alias}' rather than the base table name."
                        )
                        invalid_aliases.append(tbl)
                        diagnostic_errors.append(err)
                    else:
                        err = (
                            f"Table alias '{tbl}' referenced in hint '{hint.raw_text}' does not exist in query AST. "
                            f"Available aliases: {sorted(valid_aliases)}."
                        )
                        invalid_aliases.append(tbl)
                        diagnostic_errors.append(err)

            # Check physical indexes
            low_type = hint.hint_type.lower()
            if low_type in ("indexscan", "indexonlyscan", "bitmapscan") and not hint.is_negative:
                if hint.tables:
                    target_alias = hint.tables[0].lower()
                    if target_alias in alias_to_table and catalog is not None:
                        base_table_name = alias_to_table[target_alias]
                        tbl_schema = catalog.get_table(base_table_name)

                        if tbl_schema is not None:
                            avail_indexes = {idx.name.lower() for idx in tbl_schema.indexes}
                            avail_idx_names = [idx.name for idx in tbl_schema.indexes]

                            if hint.indexes:
                                for idx_name in hint.indexes:
                                    if idx_name.lower() not in avail_indexes:
                                        # Check if it was an unindexed column
                                        is_col = idx_name.lower() in {c.lower() for c in tbl_schema.columns.keys()}
                                        col_note = (
                                            f" ('{idx_name}' is an unindexed column on '{tbl_schema.name}')"
                                            if is_col
                                            else ""
                                        )
                                        err = (
                                            f"Index '{idx_name}' referenced in hint '{hint.raw_text}' does not exist "
                                            f"on table '{tbl_schema.name}' in physical index catalog{col_note}. "
                                            f"Available indexes: {avail_idx_names}."
                                        )
                                        invalid_indexes.append(idx_name)
                                        diagnostic_errors.append(err)
                            else:
                                # IndexScan(table) without index name
                                if not tbl_schema.indexes:
                                    err = (
                                        f"Table '{tbl_schema.name}' (alias '{target_alias}') has no indexes defined "
                                        f"in the physical index catalog for IndexScan hint '{hint.raw_text}'."
                                    )
                                    diagnostic_errors.append(err)

        is_valid = len(diagnostic_errors) == 0
        return HintValidationResult(
            is_valid=is_valid,
            parsed_hints=parsed_hints,
            diagnostic_errors=diagnostic_errors,
            invalid_aliases=invalid_aliases,
            invalid_indexes=invalid_indexes,
            syntax_errors=syntax_errors,
        )
