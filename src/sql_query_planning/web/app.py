from __future__ import annotations
import logging
from pathlib import Path
from typing import Any, Optional
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sql_query_planning.web.service import ResearchConsoleService

logger = logging.getLogger(__name__)

app = FastAPI(
    title="SQL Planning Research Console API",
    description="Research & Query-Optimization Console for Automated SQL Query Planning via TextGrad & ProTeGi",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Service instance
service = ResearchConsoleService()

STATIC_DIR = Path(__file__).parent / "static"

class RunQueryRequest(BaseModel):
    db_id: str
    question: str
    custom_sql: Optional[str] = None
    engine_mode: str = "sqlite"

class StepPromptOptRequest(BaseModel):
    phase: str = "Phase 1: Semantic SQL"

@app.get("/api/databases")
def get_databases():
    """List all indexed Spider 1.0 databases."""
    return service.get_databases()

@app.get("/api/schema/{db_id}")
def get_schema(db_id: str):
    """Retrieve relational schema, tables, columns, and foreign keys for a database."""
    schema = service.get_schema(db_id)
    if not schema:
        raise HTTPException(status_code=404, detail=f"Database '{db_id}' not found.")
    return schema

@app.get("/api/samples/{db_id}")
def get_sample_questions(db_id: str, limit: int = 6):
    """Retrieve natural-language questions from Spider dev set for the database."""
    return service.get_sample_questions(db_id, limit=limit)

@app.post("/api/run_query")
def run_query(req: RunQueryRequest):
    """Execute the full 5-stage research pipeline."""
    try:
        result = service.execute_pipeline(
            db_id=req.db_id,
            question=req.question,
            custom_sql=req.custom_sql,
            engine_mode=req.engine_mode
        )
        # Return as dict
        from dataclasses import asdict
        return asdict(result)
    except Exception as e:
        logger.exception("Error executing pipeline: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/prompt_optimization")
def get_prompt_optimization():
    """Get active beam pool, UCB ranking, and critic diagnostic gradients."""
    return service.get_prompt_optimization_state()

@app.post("/api/prompt_optimization/step")
def step_prompt_optimization(req: StepPromptOptRequest):
    """Trigger one iterative mutation step in TextGrad / ProTeGi optimizer."""
    return service.step_prompt_optimization(req.phase)

@app.post("/api/prompt_optimization/run")
def run_full_prompt_optimization(req: StepPromptOptRequest):
    """Run prompt optimization loop to full convergence and freeze prompts."""
    return service.run_full_optimization(req.phase)

@app.get("/api/dataset/splits")
def get_dataset_splits():
    """Retrieve full Spider 1.0 benchmark dataset splits, distributions, and isolation guard."""
    return service.get_dataset_splits()

@app.get("/api/prompts/comparison")
def get_prompts_comparison():
    """Retrieve baseline seed prompts versus final optimized prompts with directives and exemplars."""
    return service.get_prompt_comparison()

@app.get("/api/evaluation/test")
def get_test_evaluation():
    """Retrieve independent test evaluation on the untouched Spider 1.0 test split."""
    return service.get_test_evaluation()

@app.post("/api/evaluation/run")
def run_test_evaluation():
    """Execute or refresh test evaluation against untouched test split and save to cache."""
    return service.run_test_evaluation()

@app.post("/api/benchmark/run_full_pipeline")
def run_full_benchmark_pipeline():
    """Execute complete benchmark optimization across train and test splits, saving results to cache."""
    return service.run_full_benchmark_pipeline()

@app.get("/api/configuration")
def get_experiment_configuration():
    """Retrieve actual backend experimental configuration parameters."""
    return service.get_experiment_configuration()

@app.get("/api/benchmark/summary")
def get_benchmark_summary(
    split: str = "Development",
    difficulty: str = "All",
    db_id: Optional[str] = None
):
    """Get Spider 1.0 benchmark evaluation metrics across phases and difficulty tiers."""
    return service.get_benchmark_summary(split=split, difficulty=difficulty, db_id=db_id)

@app.get("/api/experiments")
def get_experiments():
    """List historical experiment runs."""
    return service.get_experiments()

@app.get("/api/experiments/{run_id}")
def get_experiment_detail(run_id: str):
    """Get detailed trace, config, and prompt for a specific run."""
    exp = service.get_experiment_detail(run_id)
    if not exp:
        raise HTTPException(status_code=404, detail=f"Experiment '{run_id}' not found.")
    return exp

@app.get("/api/experiments/export/jsonl")
def export_jsonl():
    """Export experiment history as JSONL."""
    content = service.export_experiments_jsonl()
    return Response(
        content=content,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": "attachment; filename=experiments.jsonl"}
    )

@app.get("/api/experiments/export/csv")
def export_csv():
    """Export experiment history as CSV."""
    content = service.export_experiments_csv()
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=experiments.csv"}
    )

# Static file serving
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.get("/")
def serve_index():
    """Serves the research console SPA."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return PlainTextResponse("SQL Planning Research Console frontend files pending build.")

def main():
    import uvicorn
    uvicorn.run("sql_query_planning.web.app:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    main()
