import pytest
from unittest.mock import MagicMock
from sql_query_planning.catalog.serializer import CatalogContextSerializer
from sql_query_planning.catalog.models import (
    ColumnInfo,
    ForeignKeyConstraint,
    CheckConstraint,
    IndexInfo,
    ColumnStats,
    TableStats,
    TableSchema,
    SchemaCatalog,
    GroundingContext,
)


def build_sample_catalog():
    u_id = ColumnInfo(name="id", data_type="integer", nullable=False, is_primary_key=True)
    u_name = ColumnInfo(name="username", data_type="varchar(50)", nullable=False)
    u_dept = ColumnInfo(name="dept_id", data_type="integer", nullable=True)

    users_fk = ForeignKeyConstraint(
        name="fk_users_dept",
        constrained_table="users",
        constrained_columns=["dept_id"],
        referenced_schema="public",
        referenced_table="departments",
        referenced_columns=["dept_id"],
        definition="FOREIGN KEY (dept_id) REFERENCES departments(dept_id)",
    )

    users_idx = IndexInfo(
        name="idx_users_username",
        table_name="users",
        schema_name="public",
        access_method="btree",
        is_unique=True,
        columns=["username"],
    )

    users_stats = TableStats(
        table_name="users",
        schema_name="public",
        estimated_rows=1500.0,
        estimated_pages=20,
        column_stats={
            "username": ColumnStats(
                column_name="username",
                null_frac=0.0,
                n_distinct=1500.0,
                correlation=0.95,
                most_common_vals=["alice", "bob"],
            )
        },
    )

    users_table = TableSchema(
        name="users",
        schema_name="public",
        columns={"id": u_id, "username": u_name, "dept_id": u_dept},
        primary_keys=["id"],
        foreign_keys=[users_fk],
        indexes=[users_idx],
        stats=users_stats,
    )

    d_id = ColumnInfo(name="dept_id", data_type="integer", nullable=False, is_primary_key=True)
    d_name = ColumnInfo(name="dept_name", data_type="text", nullable=False)

    dept_table = TableSchema(
        name="departments",
        schema_name="public",
        columns={"dept_id": d_id, "dept_name": d_name},
        primary_keys=["dept_id"],
        stats=TableStats(
            table_name="departments",
            schema_name="public",
            estimated_rows=10.0,
            estimated_pages=1,
        ),
    )

    return SchemaCatalog(
        schemas=["public"],
        tables={
            "public.users": users_table,
            "public.departments": dept_table,
        },
    )


def test_serialize_semantic_context_markdown():
    catalog = build_sample_catalog()
    serializer = CatalogContextSerializer(catalog=catalog)

    semantic_context = serializer.serialize_semantic_context()

    assert "### Schema & Constraints" in semantic_context
    assert "Table: public.users" in semantic_context
    assert "- id: integer [PRIMARY KEY] [NOT NULL]" in semantic_context
    assert "- username: varchar(50) [NOT NULL]" in semantic_context
    assert "Primary Key: (id)" in semantic_context
    assert "Foreign Keys:" in semantic_context
    assert "- (dept_id) -> departments(dept_id)" in semantic_context
    assert "Table: public.departments" in semantic_context


def test_serialize_physical_context_with_indexes_and_stats():
    catalog = build_sample_catalog()

    # Mock explain plan execution
    explain_payload = [
        {
            "Plan": {
                "Node Type": "Hash Join",
                "Join Type": "Inner",
                "Startup Cost": 1.15,
                "Total Cost": 35.80,
                "Plan Rows": 1500,
                "Plan Width": 64,
                "Hash Cond": "(u.dept_id = d.dept_id)",
                "Plans": [
                    {
                        "Node Type": "Seq Scan",
                        "Relation Name": "users",
                        "Alias": "u",
                        "Startup Cost": 0.0,
                        "Total Cost": 25.0,
                        "Plan Rows": 1500,
                        "Plan Width": 32,
                    },
                    {
                        "Node Type": "Hash",
                        "Startup Cost": 1.10,
                        "Total Cost": 1.10,
                        "Plan Rows": 10,
                        "Plan Width": 32,
                        "Plans": [
                            {
                                "Node Type": "Seq Scan",
                                "Relation Name": "departments",
                                "Alias": "d",
                                "Startup Cost": 0.0,
                                "Total Cost": 1.10,
                                "Plan Rows": 10,
                                "Plan Width": 32,
                            }
                        ],
                    },
                ],
            }
        }
    ]

    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = (explain_payload,)
    mock_conn = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    serializer = CatalogContextSerializer(
        catalog=catalog,
        connection_factory=lambda: mock_conn,
    )

    query = "SELECT u.username, d.dept_name FROM users u JOIN departments d ON u.dept_id = d.dept_id;"
    physical_context = serializer.serialize_physical_context(sql=query)

    assert "### Available Indexes" in physical_context
    assert "idx_users_username (btree, columns: [username]) [UNIQUE]" in physical_context

    assert "### Catalog Statistics" in physical_context
    assert "Table: public.users (estimated_rows: 1500, estimated_pages: 20)" in physical_context
    assert "null_frac=0.0" in physical_context
    assert "n_distinct=1500" in physical_context

    assert "### Baseline Execution Plan" in physical_context
    assert "Default Join Tree: (u d)" in physical_context
    assert "Total Cost: 35.80 | Startup Cost: 1.15 | Estimated Rows: 1500" in physical_context
    assert "Hash Join (Inner): u JOIN d ON (u.dept_id = d.dept_id)" in physical_context


def test_extract_table_names_from_sql():
    catalog = build_sample_catalog()
    serializer = CatalogContextSerializer(catalog=catalog)

    query = """
    SELECT u.username, d.dept_name
    FROM users u
    INNER JOIN departments d ON u.dept_id = d.dept_id
    WHERE u.id > 10;
    """

    tables = serializer.extract_table_names_from_sql(query)
    assert "users" in tables
    assert "departments" in tables


def test_determinism_of_serialization():
    catalog = build_sample_catalog()
    serializer = CatalogContextSerializer(catalog=catalog)

    out1 = serializer.serialize_semantic_context()
    out2 = serializer.serialize_semantic_context()
    assert out1 == out2

    ctx1 = serializer.serialize_grounding_context()
    ctx2 = serializer.serialize_grounding_context()
    assert ctx1.full_prompt_context == ctx2.full_prompt_context
