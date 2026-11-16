import pytest
from unittest.mock import MagicMock
from sql_query_planning.catalog.reflection import CatalogReflector
from sql_query_planning.catalog.models import SchemaCatalog, TableSchema, ForeignKeyConstraint


class MockCursor:
    def __init__(self, query_responses=None):
        """query_responses: dict mapping substring of SQL query to list of tuple rows."""
        self.query_responses = query_responses or {}
        self.executed_queries = []
        self.current_rows = []

    def execute(self, query, params=None):
        self.executed_queries.append((query, params))
        matched = False
        for key, rows in self.query_responses.items():
            if key in query:
                self.current_rows = rows
                matched = True
                break
        if not matched:
            self.current_rows = []
        return self

    def fetchall(self):
        return self.current_rows

    def fetchone(self):
        return self.current_rows[0] if self.current_rows else None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class MockConnection:
    def __init__(self, cursor_instance):
        self.cursor_instance = cursor_instance
        self.rolled_back = False

    def cursor(self):
        return self.cursor_instance

    def rollback(self):
        self.rolled_back = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def test_reflect_tables_and_columns():
    # Columns query returns:
    # schema_name, table_name, table_oid, column_name, data_type, is_not_null, column_index, default_value
    columns_data = [
        ("public", "users", 1001, "id", "integer", True, 1, None),
        ("public", "users", 1001, "username", "character varying(50)", True, 2, None),
        ("public", "users", 1001, "email", "text", False, 3, None),
        ("public", "departments", 1002, "dept_id", "integer", True, 1, None),
        ("public", "departments", 1002, "name", "text", True, 2, None),
    ]

    mock_cursor = MockCursor(
        query_responses={
            "pg_attribute": columns_data,
            "pg_constraint": [],
            "pg_index": [],
            "pg_stats": [],
            "reltuples": [],
        }
    )
    conn = MockConnection(mock_cursor)
    reflector = CatalogReflector(connection=conn)

    catalog = reflector.reflect_schema(schemas=["public"])

    assert isinstance(catalog, SchemaCatalog)
    assert "public.users" in catalog.tables
    assert "public.departments" in catalog.tables

    users = catalog.get_table("users")
    assert users is not None
    assert len(users.columns) == 3
    assert users.columns["id"].data_type == "integer"
    assert users.columns["id"].nullable is False
    assert users.columns["email"].nullable is True


def test_reflect_constraints_pk_fk_check():
    columns_data = [
        ("public", "orders", 2001, "order_id", "integer", True, 1, None),
        ("public", "orders", 2001, "customer_id", "integer", True, 2, None),
        ("public", "orders", 2001, "amount", "numeric(10,2)", True, 3, None),
        ("public", "customers", 2002, "id", "integer", True, 1, None),
    ]

    # Constraint query returns:
    # schema_name, table_name, constraint_name, constraint_type, constraint_definition,
    # column_indices, foreign_column_indices, foreign_schema_name, foreign_table_name
    constraints_data = [
        ("public", "orders", "pk_orders", "p", "PRIMARY KEY (order_id)", [1], None, None, None),
        (
            "public",
            "orders",
            "fk_orders_customer",
            "f",
            "FOREIGN KEY (customer_id) REFERENCES customers(id)",
            [2],
            [1],
            "public",
            "customers",
        ),
        ("public", "orders", "chk_positive_amount", "c", "CHECK ((amount > 0))", None, None, None, None),
    ]

    mock_cursor = MockCursor(
        query_responses={
            "pg_attribute": columns_data,
            "pg_constraint": constraints_data,
            "pg_index": [],
            "pg_stats": [],
            "reltuples": [],
        }
    )
    conn = MockConnection(mock_cursor)
    reflector = CatalogReflector(connection=conn)

    catalog = reflector.reflect_schema(schemas=["public"])
    orders = catalog.get_table("orders")
    assert orders is not None
    assert orders.primary_keys == ["order_id"]
    assert orders.columns["order_id"].is_primary_key is True

    assert len(orders.foreign_keys) == 1
    fk = orders.foreign_keys[0]
    assert fk.name == "fk_orders_customer"
    assert fk.constrained_columns == ["customer_id"]
    assert fk.referenced_table == "customers"
    assert fk.referenced_columns == ["id"]

    assert len(orders.check_constraints) == 1
    chk = orders.check_constraints[0]
    assert chk.name == "chk_positive_amount"
    assert "amount > 0" in chk.expression


def test_reflect_physical_indexes():
    columns_data = [
        ("public", "items", 3001, "id", "integer", True, 1, None),
        ("public", "items", 3001, "category", "text", True, 2, None),
        ("public", "items", 3001, "price", "numeric", True, 3, None),
    ]

    # Index query returns:
    # schema_name, table_name, index_name, access_method, is_unique, is_primary, index_definition, column_names
    indexes_data = [
        (
            "public",
            "items",
            "items_pkey",
            "btree",
            True,
            True,
            "CREATE UNIQUE INDEX items_pkey ON public.items USING btree (id)",
            ["id"],
        ),
        (
            "public",
            "items",
            "idx_items_cat_price",
            "btree",
            False,
            False,
            "CREATE INDEX idx_items_cat_price ON public.items USING btree (category, price)",
            ["category", "price"],
        ),
        (
            "public",
            "items",
            "idx_items_hash_cat",
            "hash",
            False,
            False,
            "CREATE INDEX idx_items_hash_cat ON public.items USING hash (category)",
            ["category"],
        ),
    ]

    mock_cursor = MockCursor(
        query_responses={
            "pg_attribute": columns_data,
            "pg_constraint": [],
            "pg_index": indexes_data,
            "pg_stats": [],
            "reltuples": [],
        }
    )
    conn = MockConnection(mock_cursor)
    reflector = CatalogReflector(connection=conn)

    indexes_by_table = reflector.reflect_indexes(schemas=["public"])
    assert "public.items" in indexes_by_table
    item_indexes = indexes_by_table["public.items"]
    assert len(item_indexes) == 3

    btree_idx = next(i for i in item_indexes if i.name == "idx_items_cat_price")
    assert btree_idx.access_method == "btree"
    assert btree_idx.is_unique is False
    assert btree_idx.columns == ["category", "price"]

    hash_idx = next(i for i in item_indexes if i.name == "idx_items_hash_cat")
    assert hash_idx.access_method == "hash"
    assert hash_idx.columns == ["category"]


def test_reflect_table_and_column_statistics():
    table_stats_data = [
        ("public", "products", 50000.0, 150),
    ]

    column_stats_data = [
        (
            "public",
            "products",
            "product_id",
            0.0,
            4,
            50000.0,
            1.0,
            '{"1","2","3"}',
            "{0.0001,0.0001,0.0001}",
            '{"1","10000","20000","30000","40000","50000"}',
        ),
        (
            "public",
            "products",
            "category",
            0.02,
            12,
            10.0,
            0.45,
            '{"Electronics","Clothing","Books"}',
            "{0.40,0.35,0.15}",
            None,
        ),
    ]

    mock_cursor = MockCursor(
        query_responses={
            "reltuples": table_stats_data,
            "pg_stats": column_stats_data,
        }
    )
    conn = MockConnection(mock_cursor)
    reflector = CatalogReflector(connection=conn)

    stats = reflector.reflect_statistics(schemas=["public"], table_names=["products"])
    assert "public.products" in stats
    prod_stats = stats["public.products"]
    assert prod_stats.estimated_rows == 50000.0
    assert prod_stats.estimated_pages == 150

    assert "category" in prod_stats.column_stats
    cat_stats = prod_stats.column_stats["category"]
    assert cat_stats.null_frac == 0.02
    assert cat_stats.n_distinct == 10.0
    assert cat_stats.correlation == 0.45
    assert cat_stats.most_common_vals == ["Electronics", "Clothing", "Books"]


def test_multi_namespace_reflection():
    columns_data = [
        ("public", "t1", 101, "id", "int", True, 1, None),
        ("benchmark_1", "t1", 201, "id", "bigint", True, 1, None),
    ]
    mock_cursor = MockCursor(
        query_responses={
            "pg_attribute": columns_data,
            "pg_constraint": [],
            "pg_index": [],
            "pg_stats": [],
            "reltuples": [],
        }
    )
    conn = MockConnection(mock_cursor)
    reflector = CatalogReflector(connection=conn)

    catalog = reflector.reflect_schema(schemas=["public", "benchmark_1"])
    assert "public.t1" in catalog.tables
    assert "benchmark_1.t1" in catalog.tables
    assert catalog.get_table("t1", schema_name="public").columns["id"].data_type == "int"
    assert catalog.get_table("t1", schema_name="benchmark_1").columns["id"].data_type == "bigint"
