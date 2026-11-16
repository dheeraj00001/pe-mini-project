import pytest
from sql_query_planning.catalog.models import (
    ColumnInfo,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
)
from sql_query_planning.optimizer.validator import PreExecutionHintValidator


@pytest.fixture
def catalog_fixture():
    dept = TableSchema(
        name="departments",
        schema_name="public",
        columns={
            "dept_id": ColumnInfo(name="dept_id", data_type="integer", is_primary_key=True),
            "dept_name": ColumnInfo(name="dept_name", data_type="text"),
        },
        primary_keys=["dept_id"],
        indexes=[
            IndexInfo(
                name="pk_departments",
                table_name="departments",
                access_method="btree",
                is_unique=True,
                is_primary=True,
                columns=["dept_id"],
            )
        ],
    )
    emp = TableSchema(
        name="employees",
        schema_name="public",
        columns={
            "emp_id": ColumnInfo(name="emp_id", data_type="integer", is_primary_key=True),
            "dept_id": ColumnInfo(name="dept_id", data_type="integer"),
            "name": ColumnInfo(name="name", data_type="text"),
            "salary": ColumnInfo(name="salary", data_type="numeric"),
        },
        primary_keys=["emp_id"],
        indexes=[
            IndexInfo(
                name="pk_employees",
                table_name="employees",
                access_method="btree",
                is_unique=True,
                is_primary=True,
                columns=["emp_id"],
            ),
            IndexInfo(
                name="idx_emp_dept",
                table_name="employees",
                access_method="btree",
                is_unique=False,
                columns=["dept_id"],
            ),
        ],
    )
    logs = TableSchema(
        name="audit_logs",
        schema_name="public",
        columns={
            "log_id": ColumnInfo(name="log_id", data_type="integer"),
            "msg": ColumnInfo(name="msg", data_type="text"),
        },
        indexes=[],  # No indexes
    )
    return SchemaCatalog(
        schemas=["public"],
        tables={
            "departments": dept,
            "employees": emp,
            "audit_logs": logs,
        },
    )


def test_validator_extract_sql_aliases():
    validator = PreExecutionHintValidator()
    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    aliases = validator.extract_sql_aliases(sql)
    assert aliases == {"e": "employees", "d": "departments"}

    sql_as = "SELECT * FROM employees AS emp, departments AS dept WHERE emp.dept_id = dept.dept_id;"
    aliases_as = validator.extract_sql_aliases(sql_as)
    assert aliases_as == {"emp": "employees", "dept": "departments"}

    sql_no_alias = "SELECT * FROM departments WHERE dept_id = 1;"
    aliases_no_alias = validator.extract_sql_aliases(sql_no_alias)
    assert aliases_no_alias == {"departments": "departments"}


def test_validator_parses_valid_hint_string():
    validator = PreExecutionHintValidator()
    hint_str = "/*+ Leading((e d)) HashJoin(e d) IndexScan(e idx_emp_dept) SeqScan(d) */"
    parsed, syntax_errors = validator.parse_hint_string(hint_str)
    assert len(syntax_errors) == 0
    assert len(parsed) == 4

    types = [h.hint_type for h in parsed]
    assert types == ["Leading", "HashJoin", "IndexScan", "SeqScan"]

    assert parsed[0].tables == ["e", "d"]
    assert parsed[1].tables == ["e", "d"]
    assert parsed[2].tables == ["e"]
    assert parsed[2].indexes == ["idx_emp_dept"]
    assert parsed[3].tables == ["d"]


def test_validator_rejects_malformed_syntax():
    validator = PreExecutionHintValidator()

    # Unbalanced parentheses
    parsed, errs = validator.parse_hint_string("/*+ HashJoin(e d */")
    assert len(errs) > 0
    assert "parentheses" in errs[0].lower() or "unbalanced" in errs[0].lower() or "syntax" in errs[0].lower()

    # Unknown hint name
    parsed, errs = validator.parse_hint_string("/*+ MagicJoin(e d) */")
    assert len(errs) > 0
    assert "unknown hint" in errs[0].lower()

    # Empty arguments
    parsed, errs = validator.parse_hint_string("/*+ HashJoin() */")
    assert len(errs) > 0


def test_validator_accepts_valid_hints(catalog_fixture):
    validator = PreExecutionHintValidator()
    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    hint = "/*+ Leading((d e)) HashJoin(d e) IndexScan(e idx_emp_dept) */"

    result = validator.validate(hint, sql, catalog=catalog_fixture)
    assert result.is_valid is True
    assert len(result.diagnostic_errors) == 0
    assert len(result.parsed_hints) == 3


def test_validator_rejects_non_existent_table_alias(catalog_fixture):
    validator = PreExecutionHintValidator()
    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    # 'x' does not exist in query AST
    hint = "/*+ HashJoin(e x) */"

    result = validator.validate(hint, sql, catalog=catalog_fixture)
    assert result.is_valid is False
    assert len(result.invalid_aliases) == 1
    assert "x" in result.invalid_aliases
    assert any("x" in err and "does not exist in query ast" in err.lower() for err in result.diagnostic_errors)


def test_validator_rejects_table_name_when_aliased(catalog_fixture):
    validator = PreExecutionHintValidator()
    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"
    # Hint specifies 'employees' instead of alias 'e'
    hint = "/*+ HashJoin(employees d) */"

    result = validator.validate(hint, sql, catalog=catalog_fixture)
    assert result.is_valid is False
    assert "employees" in result.invalid_aliases
    assert any("aliased as 'e'" in err for err in result.diagnostic_errors)


def test_validator_rejects_hallucinated_index_or_unindexed_column(catalog_fixture):
    validator = PreExecutionHintValidator()
    sql = "SELECT e.name, d.dept_name FROM employees e JOIN departments d ON e.dept_id = d.dept_id;"

    # 'idx_hallucinated' does not exist on employees
    hint = "/*+ IndexScan(e idx_hallucinated) */"
    result = validator.validate(hint, sql, catalog=catalog_fixture)
    assert result.is_valid is False
    assert "idx_hallucinated" in result.invalid_indexes
    assert any("idx_hallucinated" in err for err in result.diagnostic_errors)

    # Column 'salary' is not indexed
    hint_col = "/*+ IndexScan(e salary) */"
    result_col = validator.validate(hint_col, sql, catalog=catalog_fixture)
    assert result_col.is_valid is False
    assert "salary" in result_col.invalid_indexes


def test_validator_rejects_index_scan_on_table_without_indexes(catalog_fixture):
    validator = PreExecutionHintValidator()
    sql = "SELECT * FROM audit_logs a;"
    # audit_logs has 0 indexes
    hint = "/*+ IndexScan(a) */"

    result = validator.validate(hint, sql, catalog=catalog_fixture)
    assert result.is_valid is False
    assert any("audit_logs" in err and "no indexes" in err.lower() for err in result.diagnostic_errors)
