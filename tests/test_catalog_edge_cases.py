import pytest
from unittest.mock import MagicMock
from sql_query_planning.catalog.reflection import CatalogReflector, parse_pg_array, parse_float_array
from sql_query_planning.catalog.serializer import CatalogContextSerializer
from sql_query_planning.catalog.models import (
    ColumnInfo,
    IndexInfo,
    SchemaCatalog,
    TableSchema,
    TableStats,
)


def test_parse_pg_array_variations():
    assert parse_pg_array(None) is None
    assert parse_pg_array(["a", "b"]) == ["a", "b"]
    assert parse_pg_array(123) == ["123"]
    assert parse_pg_array("") == []
    assert parse_pg_array("{}") == []
    assert parse_pg_array('{"hello, world","foo"}') == ["hello, world", "foo"]
    assert parse_pg_array("{1,2,3}") == ["1", "2", "3"]

    assert parse_float_array(None) is None
    assert parse_float_array("{0.1,0.25,invalid,0.5}") == [0.1, 0.25, 0.5]


def test_reflector_connection_factory_resolution():
    mock_conn = MagicMock()
    reflector = CatalogReflector(connection_factory=lambda: mock_conn)
    assert reflector._get_connection() == mock_conn

    with pytest.raises(ValueError, match="No valid connection"):
        CatalogReflector()._get_connection()


def test_reflect_regex_constraint_and_unique_fallbacks():
    # Test fallback parsing when column indices are None
    columns_data = [
        ("public", "items", 101, "item_id", "int", True, 1, None),
        ("public", "items", 101, "sku", "text", True, 2, None),
        ("public", "items", 101, "price", "numeric", True, 3, None),
        ("public", "categories", 102, "cat_id", "int", True, 1, None),
    ]

    constraints_data = [
        ("public", "items", "pk_items", "p", "PRIMARY KEY (item_id)", None, None, None, None),
        (
            "public",
            "items",
            "fk_items_cat",
            "f",
            "FOREIGN KEY (cat_id) REFERENCES public.categories(cat_id)",
            None,
            None,
            None,
            None,
        ),
        ("public", "items", "uq_items_sku", "u", "UNIQUE (sku)", None, None, None, None),
        ("public", "items", "chk_price", "c", "CHECK (price > 0)", None, None, None, None),
    ]

    indexes_data = [
        (
            "public",
            "items",
            "idx_items_sku",
            "btree",
            True,
            False,
            "CREATE UNIQUE INDEX idx_items_sku ON public.items USING btree (sku)",
            None,
        )
    ]

    mock_cursor = MagicMock()
    mock_cursor.fetchall.side_effect = [
        columns_data,
        constraints_data,
        indexes_data,
        [],  # table stats
        [],  # col stats
    ]
    mock_conn = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    reflector = CatalogReflector(connection=mock_conn)
    catalog = reflector.reflect_schema(schemas=["public"])

    items = catalog.get_table("items")
    assert items is not None
    assert items.primary_keys == ["item_id"]
    assert items.columns["item_id"].is_primary_key is True

    assert len(items.foreign_keys) == 1
    assert items.foreign_keys[0].constrained_columns == ["cat_id"]
    assert items.foreign_keys[0].referenced_table == "categories"
    assert items.foreign_keys[0].referenced_columns == ["cat_id"]

    assert len(items.unique_constraints) == 1
    assert items.unique_constraints[0].columns == ["sku"]

    assert len(items.check_constraints) == 1
    assert items.check_constraints[0].expression == "price > 0"

    assert len(items.indexes) == 1
    assert items.indexes[0].columns == ["sku"]


def test_serializer_empty_indexes_and_stats_rendering():
    table = TableSchema(
        name="simple",
        schema_name="public",
        columns={"id": ColumnInfo(name="id", data_type="int")},
    )
    catalog = SchemaCatalog(schemas=["public"], tables={"public.simple": table})

    serializer = CatalogContextSerializer(catalog=catalog)
    idx_text = serializer.serialize_indexes_section()
    assert "No user indexes defined." in idx_text

    stats_text = serializer.serialize_statistics_section()
    assert "estimated_rows: 0" in stats_text


def test_serializer_executor_integration():
    mock_executor = MagicMock()
    mock_conn = MagicMock()
    mock_executor._get_connection.return_value = mock_conn

    serializer = CatalogContextSerializer(executor=mock_executor)
    assert serializer._get_connection() == mock_conn


def test_serializer_regex_table_extraction_with_schemas():
    serializer = CatalogContextSerializer()
    sql = "SELECT * FROM public.orders o JOIN reporting.sales s ON o.id = s.order_id WHERE o.total > 10;"
    tables = serializer.extract_table_names_from_sql(sql)
    assert set(tables) == {"orders", "sales"}
