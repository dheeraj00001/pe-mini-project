from __future__ import annotations
from typing import Any, Optional, Union
from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    default_value: Optional[str] = None
    is_primary_key: bool = False
    column_index: int = 1


class ForeignKeyConstraint(BaseModel):
    name: str
    constrained_table: str
    constrained_columns: list[str] = Field(default_factory=list)
    referenced_schema: Optional[str] = None
    referenced_table: str
    referenced_columns: list[str] = Field(default_factory=list)
    definition: Optional[str] = None


class CheckConstraint(BaseModel):
    name: str
    table_name: str
    expression: str


class UniqueConstraint(BaseModel):
    name: str
    table_name: str
    columns: list[str] = Field(default_factory=list)


class IndexInfo(BaseModel):
    name: str
    table_name: str
    schema_name: str = "public"
    access_method: str = "btree"  # btree, hash, gin, gist, brin
    is_unique: bool = False
    is_primary: bool = False
    columns: list[str] = Field(default_factory=list)  # sequential ordering
    definition: Optional[str] = None


class ColumnStats(BaseModel):
    column_name: str
    null_frac: float = 0.0
    avg_width: Optional[int] = None
    n_distinct: float = 0.0
    correlation: Optional[float] = None
    most_common_vals: Optional[list[str]] = None
    most_common_freqs: Optional[list[float]] = None
    histogram_bounds: Optional[list[str]] = None


class TableStats(BaseModel):
    table_name: str
    schema_name: str = "public"
    estimated_rows: float = 0.0  # reltuples
    estimated_pages: int = 0  # relpages
    column_stats: dict[str, ColumnStats] = Field(default_factory=dict)


class TableSchema(BaseModel):
    name: str
    schema_name: str = "public"
    columns: dict[str, ColumnInfo] = Field(default_factory=dict)
    primary_keys: list[str] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyConstraint] = Field(default_factory=list)
    check_constraints: list[CheckConstraint] = Field(default_factory=list)
    unique_constraints: list[UniqueConstraint] = Field(default_factory=list)
    indexes: list[IndexInfo] = Field(default_factory=list)
    stats: Optional[TableStats] = None

    @property
    def qualified_name(self) -> str:
        return f"{self.schema_name}.{self.name}"


class SchemaCatalog(BaseModel):
    schemas: list[str] = Field(default_factory=list)
    tables: dict[str, TableSchema] = Field(default_factory=dict)

    def get_table(self, table_name: str, schema_name: Optional[str] = None) -> Optional[TableSchema]:
        """Resolves a table by unqualified name or explicit schema namespace."""
        if schema_name:
            qualified = f"{schema_name}.{table_name}"
            if qualified in self.tables:
                return self.tables[qualified]

        if table_name in self.tables:
            return self.tables[table_name]

        for tbl in self.tables.values():
            if tbl.name == table_name:
                return tbl
        return None


class ExecutionPlanNode(BaseModel):
    node_type: str
    relation_name: Optional[str] = None
    schema_name: Optional[str] = None
    alias: Optional[str] = None
    index_name: Optional[str] = None
    join_type: Optional[str] = None
    startup_cost: float = 0.0
    total_cost: float = 0.0
    plan_rows: float = 0.0
    plan_width: int = 0
    filter_expr: Optional[str] = None
    hash_cond: Optional[str] = None
    merge_cond: Optional[str] = None
    join_filter: Optional[str] = None
    index_cond: Optional[str] = None
    plans: list[ExecutionPlanNode] = Field(default_factory=list)


class JoinOperatorInfo(BaseModel):
    operator: str  # Hash Join, Nested Loop, Merge Join
    join_type: Optional[str] = None  # Inner, Left, Right, Full
    outer_relation: Optional[str] = None
    inner_relation: Optional[str] = None
    condition: Optional[str] = None


class ScanMethodInfo(BaseModel):
    relation_name: str
    alias: Optional[str] = None
    scan_type: str  # Seq Scan, Index Scan, Index Only Scan, Bitmap Heap Scan, etc.
    index_name: Optional[str] = None
    filter_expr: Optional[str] = None
    index_cond: Optional[str] = None
    estimated_rows: float = 0.0
    startup_cost: float = 0.0
    total_cost: float = 0.0


class BaselinePlanTree(BaseModel):
    root: ExecutionPlanNode
    startup_cost: float = 0.0
    total_cost: float = 0.0
    plan_rows: float = 0.0
    join_tree_expression: str = ""  # e.g. "(o c)" or "((l o) c)"
    join_operators: list[JoinOperatorInfo] = Field(default_factory=list)
    scan_methods: dict[str, ScanMethodInfo] = Field(default_factory=dict)
    raw_json: Optional[Union[dict[str, Any], list[Any]]] = None


class GroundingContext(BaseModel):
    schema_context: str
    indexes_context: str
    statistics_context: str
    baseline_plan_context: Optional[str] = None
    full_prompt_context: str
