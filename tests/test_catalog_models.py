import pytest
from sql_query_planning.catalog.models import (
    ColumnInfo,
    ForeignKeyConstraint,
    CheckConstraint,
    UniqueConstraint,
    IndexInfo,
    ColumnStats,
    TableStats,
    TableSchema,
    SchemaCatalog,
    ExecutionPlanNode,
    BaselinePlanTree,
    GroundingContext,
)

def test_column_info_defaults_and_validation():
    col = ColumnInfo(name="id", data_type="integer", nullable=False, is_primary_key=True)
    assert col.name == "id"
    assert col.data_type == "integer"
    assert col.nullable is False
    assert col.is_primary_key is True
    assert col.default_value is None

def test_table_schema_and_catalog_lookup():
    col1 = ColumnInfo(name="id", data_type="integer", nullable=False, is_primary_key=True)
    col2 = ColumnInfo(name="name", data_type="text", nullable=True)
    fk = ForeignKeyConstraint(
        name="fk_users_dept",
        constrained_table="users",
        constrained_columns=["dept_id"],
        referenced_schema="public",
        referenced_table="departments",
        referenced_columns=["id"],
        definition="FOREIGN KEY (dept_id) REFERENCES departments(id)",
    )
    idx = IndexInfo(
        name="idx_users_name",
        table_name="users",
        schema_name="public",
        access_method="btree",
        is_unique=False,
        columns=["name"],
    )
    table = TableSchema(
        name="users",
        schema_name="public",
        columns={"id": col1, "name": col2},
        primary_keys=["id"],
        foreign_keys=[fk],
        indexes=[idx],
    )
    assert table.qualified_name == "public.users"

    catalog = SchemaCatalog(
        schemas=["public"],
        tables={"public.users": table},
    )

    # Lookup by unqualified name
    found = catalog.get_table("users")
    assert found is not None
    assert found.name == "users"

    # Lookup by qualified name
    found_qual = catalog.get_table("users", schema_name="public")
    assert found_qual is not None
    assert found_qual.name == "users"

    # Non-existent lookup
    assert catalog.get_table("orders") is None

def test_multi_namespace_catalog_resolution():
    t_public = TableSchema(
        name="orders",
        schema_name="public",
        columns={"id": ColumnInfo(name="id", data_type="integer")},
    )
    t_bench = TableSchema(
        name="orders",
        schema_name="bench_schema",
        columns={"id": ColumnInfo(name="id", data_type="bigint")},
    )

    catalog = SchemaCatalog(
        schemas=["public", "bench_schema"],
        tables={
            "public.orders": t_public,
            "bench_schema.orders": t_bench,
        },
    )

    # Scoped namespace resolution
    resolved_bench = catalog.get_table("orders", schema_name="bench_schema")
    assert resolved_bench is not None
    assert resolved_bench.columns["id"].data_type == "bigint"

    resolved_public = catalog.get_table("orders", schema_name="public")
    assert resolved_public is not None
    assert resolved_public.columns["id"].data_type == "integer"
