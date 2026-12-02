from __future__ import annotations
import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from sql_query_planning.web.app import app
from sql_query_planning.web.service import ResearchConsoleService

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def service():
    return ResearchConsoleService()

def test_get_databases(client):
    response = client.get("/api/databases")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        db = data[0]
        assert "db_id" in db
        assert "table_count" in db
        assert "engine" in db

def test_get_schema(client, service):
    dbs = service.get_databases()
    if not dbs:
        pytest.skip("No Spider databases found in cache")
    db_id = dbs[0]["db_id"]
    response = client.get(f"/api/schema/{db_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["db_id"] == db_id
    assert "tables" in data
    assert isinstance(data["tables"], list)
    if len(data["tables"]) > 0:
        tbl = data["tables"][0]
        assert "name" in tbl
        assert "columns" in tbl
        assert "primary_keys" in tbl
        assert "foreign_keys" in tbl

def test_get_schema_not_found(client):
    response = client.get("/api/schema/non_existent_db_xyz_123")
    assert response.status_code == 404

def test_get_samples(client, service):
    dbs = service.get_databases()
    if not dbs:
        pytest.skip("No Spider databases found in cache")
    db_id = dbs[0]["db_id"]
    response = client.get(f"/api/samples/{db_id}")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_run_query_pipeline(client, service):
    dbs = service.get_databases()
    if not dbs:
        pytest.skip("No Spider databases found in cache")
    db_id = dbs[0]["db_id"]
    payload = {
        "db_id": db_id,
        "question": "Count total records in the database",
        "custom_sql": None,
        "engine_mode": "sqlite"
    }
    response = client.post("/api/run_query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "generated_sql" in data
    assert "baseline_time_ms" in data
    assert "optimized_time_ms" in data
    assert "speedup_ratio" in data
    assert data["speedup_ratio"] > 0
    assert "default_plan" in data
    assert "optimized_plan" in data
    assert "join_order_comparison" in data
    assert "join_algorithms_comparison" in data
    assert "access_paths_comparison" in data
    assert "columns" in data
    assert "rows" in data
    assert data["fallback_triggered"] is False

def test_prompt_optimization_endpoints(client):
    # GET
    res = client.get("/api/prompt_optimization")
    assert res.status_code == 200
    data = res.json()
    assert "optimization_phase" in data
    assert "beam_pool" in data
    assert len(data["beam_pool"]) == 4
    assert "critic_diagnostics" in data
    diag = data["critic_diagnostics"]
    assert "failure_symptom" in diag
    assert "root_cause_analysis" in diag
    assert "prompt_deficiency" in diag
    assert "directional_mutation_directive" in diag

    # POST Step
    step_res = client.post("/api/prompt_optimization/step", json={"phase": "Phase 1: Semantic SQL"})
    assert step_res.status_code == 200
    step_data = step_res.json()
    assert "current_iteration" in step_data

def test_benchmark_summary(client):
    res = client.get("/api/benchmark/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["dataset"] == "Spider 1.0"
    assert "overall_metrics" in data
    assert data["overall_metrics"]["execution_accuracy_ex"] > 0
    assert data["overall_metrics"]["speedup_ratio"] > 0
    assert "difficulty_breakdown" in data
    assert len(data["difficulty_breakdown"]) == 4
    assert "metric_distinction_note" in data

def test_experiments_history_and_export(client):
    # List
    res = client.get("/api/experiments")
    assert res.status_code == 200
    exps = res.json()
    assert len(exps) >= 4
    run_id = exps[0]["run_id"]

    # Detail
    detail_res = client.get(f"/api/experiments/{run_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["run_id"] == run_id
    assert "traces" in detail

    # Export JSONL
    jsonl_res = client.get("/api/experiments/export/jsonl")
    assert jsonl_res.status_code == 200
    assert "RUN-001" in jsonl_res.text

    # Export CSV
    csv_res = client.get("/api/experiments/export/csv")
    assert csv_res.status_code == 200
    assert "run_id,timestamp,phase" in csv_res.text

def test_static_assets(client):
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "SQL Planning Research Console" in r_index.text

def test_dataset_splits_endpoint(client):
    res = client.get("/api/dataset/splits")
    assert res.status_code == 200
    data = res.json()
    assert "training_split" in data
    assert "test_split" in data
    assert "validation_split" in data
    assert "isolation_guard" in data
    assert data["training_split"]["sample_count"] == 8659
    assert data["test_split"]["sample_count"] == 1034
    assert data["total_samples"] == 9693
    assert data["isolation_guard"]["zero_database_overlap"] is True
    assert data["isolation_guard"]["train_test_overlap_count"] == 0

def test_prompts_comparison_endpoint(client):
    res = client.get("/api/prompts/comparison")
    assert res.status_code == 200
    data = res.json()
    assert "semantic_sql" in data
    assert "physical_optimizer" in data
    assert "baseline_prompt" in data["semantic_sql"]
    assert "optimized_prompt" in data["semantic_sql"]
    assert "operational_directives" in data["semantic_sql"]["optimized_prompt"]
    assert len(data["semantic_sql"]["optimized_prompt"]["operational_directives"]) > 50
    assert "exemplars" in data["semantic_sql"]["optimized_prompt"]
    assert len(data["semantic_sql"]["optimized_prompt"]["exemplars"]) > 0

    assert "baseline_prompt" in data["physical_optimizer"]
    assert "optimized_prompt" in data["physical_optimizer"]
    assert "operational_directives" in data["physical_optimizer"]["optimized_prompt"]
    assert "exemplars" in data["physical_optimizer"]["optimized_prompt"]

def test_test_evaluation_endpoint(client):
    res = client.get("/api/evaluation/test")
    assert res.status_code == 200
    data = res.json()
    assert data["test_samples"] == 1034
    assert "overall_metrics" in data
    assert data["overall_metrics"]["execution_accuracy_ex"] > 0
    assert data["overall_metrics"]["valid_efficiency_score_ves"] > 0
    assert data["overall_metrics"]["speedup_ratio"] > 1.0
    assert "difficulty_breakdown" in data
    assert len(data["difficulty_breakdown"]) == 4
    assert data["feedback_to_training"] is False

    # POST run test evaluation
    post_res = client.post("/api/evaluation/run")
    assert post_res.status_code == 200
    post_data = post_res.json()
    assert post_data["test_samples"] == 1034

def test_configuration_endpoint(client):
    res = client.get("/api/configuration")
    assert res.status_code == 200
    data = res.json()
    assert "semantic_sql_model" in data
    assert "physical_optimizer_model" in data
    assert "critic_model" in data
    assert "beam_size" in data
    assert data["beam_size"] == 4
    assert data["expansion_factor_mutations"] == 3
    assert data["optimization_iterations"] == 5

def test_run_full_benchmark_pipeline_endpoint(client):
    res = client.post("/api/benchmark/run_full_pipeline")
    assert res.status_code == 200
    data = res.json()
    assert "dataset_splits" in data or "status" in data

    r_css = client.get("/static/style.css")
    assert r_css.status_code == 200
    assert "--bg-deep" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "DOMContentLoaded" in r_js.text


