#!/usr/bin/env python3
"""
=============================================================
FastAPI — AI Data Agent
=============================================================
Endpoints:
  GET  /health            Health check
  POST /run               Start pipeline for a company
  GET  /status/{task_id}  Check pipeline status
  GET  /result/{task_id}  Get final result

Usage:
    pip install fastapi uvicorn
    uvicorn api:app --reload

Then open: http://localhost:8000/docs
=============================================================
"""

import json
import os
import sys
import uuid
import threading
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

# ── In-memory task store ──────────────────────────────────────
# { task_id: { status, company_name, started_at, finished_at, result, error } }
TASKS: dict = {}
OUTPUT_DIR  = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── FastAPI app ───────────────────────────────────────────────
app = FastAPI(
    title="AI Data Agent API",
    description="LangGraph-powered company research pipeline with pytest validation",
    version="1.0.0",
)


# =============================================================
# REQUEST / RESPONSE MODELS
# =============================================================
class RunRequest(BaseModel):
    company_name: str
    max_repairs:  int = 3


class RunResponse(BaseModel):
    task_id:      str
    company_name: str
    status:       str
    message:      str


class StatusResponse(BaseModel):
    task_id:      str
    company_name: str
    status:       str        # pending | running | done | failed
    started_at:   str
    finished_at:  Optional[str] = None
    repair_attempts: int = 0
    coverage_pct: Optional[float] = None


class ResultResponse(BaseModel):
    task_id:               str
    company_name:          str
    status:                str
    golden_record_path:    Optional[str] = None
    validation_report_path: Optional[str] = None
    pytest_report_path:    Optional[str] = None
    pydantic_report:       Optional[dict] = None
    pytest_report:         Optional[dict] = None
    summary:               Optional[dict] = None


# =============================================================
# BACKGROUND TASK — runs LangGraph pipeline
# =============================================================
def run_pipeline_task(task_id: str, company_name: str, max_repairs: int):
    """Runs in a background thread."""
    TASKS[task_id]["status"]     = "running"
    TASKS[task_id]["started_at"] = datetime.now().isoformat()

    try:
        from langgraph_agent import run
        final_state = run(company_name, max_repairs)

        # Save reports to output folder
        safe = "".join(c if c.isalnum() else "_" for c in company_name)

        # Save pytest report
        pytest_report_path = os.path.join(OUTPUT_DIR, f"{safe}_pytest_report.json")
        with open(pytest_report_path, "w") as f:
            json.dump(final_state.get("pytest_report", {}), f, indent=2)

        # Save pydantic/validation report
        validation_report_path = os.path.join(OUTPUT_DIR, f"{safe}_validation_report.json")
        with open(validation_report_path, "w") as f:
            json.dump(final_state.get("pydantic_report", {}), f, indent=2)

        golden_record_path = os.path.join(OUTPUT_DIR, f"{safe}_final.json")

        # Build summary
        pydantic_report = final_state.get("pydantic_report", {})
        pytest_report   = final_state.get("pytest_report", {})
        summary = {
            "company_name":    company_name,
            "coverage_pct":    pydantic_report.get("coverage_pct", 0),
            "fields_filled":   pydantic_report.get("filled_fields", 0),
            "fields_missing":  pydantic_report.get("null_fields", 0),
            "pytest_passed":   pytest_report.get("passed", 0),
            "pytest_failed":   pytest_report.get("failed", 0),
            "all_tests_pass":  pytest_report.get("all_passed", False),
            "repair_attempts": final_state.get("repair_attempts", 0),
            "providers_used":  list(final_state.get("validated_outputs", {}).keys()),
            "provider_errors": final_state.get("provider_errors", {}),
        }

        TASKS[task_id].update({
            "status":                "done",
            "finished_at":           datetime.now().isoformat(),
            "golden_record_path":    golden_record_path,
            "validation_report_path": validation_report_path,
            "pytest_report_path":    pytest_report_path,
            "pydantic_report":       pydantic_report,
            "pytest_report":         pytest_report,
            "summary":               summary,
            "repair_attempts":       final_state.get("repair_attempts", 0),
            "coverage_pct":          pydantic_report.get("coverage_pct", 0),
        })

    except Exception as e:
        TASKS[task_id].update({
            "status":      "failed",
            "finished_at": datetime.now().isoformat(),
            "error":       str(e),
        })
        print(f"  ❌ Pipeline error for task {task_id}: {e}")


# =============================================================
# ENDPOINTS
# =============================================================

# ── GET /health ───────────────────────────────────────────────
@app.get("/health", tags=["Health"])
def health_check():
    """Check if the API is running."""
    return {
        "status":    "healthy",
        "timestamp": datetime.now().isoformat(),
        "version":   "1.0.0",
        "providers": {
            "groq":        bool(os.getenv("GROQ_API_KEY") and "your_" not in os.getenv("GROQ_API_KEY", "")),
            "gemini":      bool(os.getenv("GEMINI_API_KEY") and "your_" not in os.getenv("GEMINI_API_KEY", "")),
            "huggingface": bool(os.getenv("HF_API_KEY") and "hf_" in os.getenv("HF_API_KEY", "")),
        }
    }


# ── POST /run ─────────────────────────────────────────────────
@app.post("/run", response_model=RunResponse, tags=["Pipeline"])
def run_pipeline(request: RunRequest):
    """
    Start the LangGraph pipeline for a company.
    Returns a task_id to track progress.
    """
    if not request.company_name.strip():
        raise HTTPException(status_code=400, detail="company_name cannot be empty")

    task_id = str(uuid.uuid4())

    # Store task
    TASKS[task_id] = {
        "task_id":       task_id,
        "company_name":  request.company_name,
        "status":        "pending",
        "started_at":    datetime.now().isoformat(),
        "finished_at":   None,
        "repair_attempts": 0,
        "coverage_pct":  None,
        "error":         None,
    }

    # Run pipeline in background thread
    thread = threading.Thread(
        target=run_pipeline_task,
        args=(task_id, request.company_name, request.max_repairs),
        daemon=True
    )
    thread.start()

    return RunResponse(
        task_id=task_id,
        company_name=request.company_name,
        status="pending",
        message=f"Pipeline started! Use GET /status/{task_id} to check progress.",
    )


# ── GET /status/{task_id} ─────────────────────────────────────
@app.get("/status/{task_id}", response_model=StatusResponse, tags=["Pipeline"])
def get_status(task_id: str):
    """
    Check the status of a running pipeline.
    Status: pending | running | done | failed
    """
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")

    task = TASKS[task_id]
    return StatusResponse(
        task_id=task_id,
        company_name=task["company_name"],
        status=task["status"],
        started_at=task["started_at"],
        finished_at=task.get("finished_at"),
        repair_attempts=task.get("repair_attempts", 0),
        coverage_pct=task.get("coverage_pct"),
    )


# ── GET /result/{task_id} ─────────────────────────────────────
@app.get("/result/{task_id}", response_model=ResultResponse, tags=["Pipeline"])
def get_result(task_id: str):
    """
    Retrieve the full pipeline result once status == 'done'.
    Returns golden_record_path, validation_report_path,
    pytest_report_path, and a summary of test results.
    """
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")

    task = TASKS[task_id]

    if task["status"] == "pending":
        raise HTTPException(status_code=202, detail="Pipeline is pending. Try again shortly.")

    if task["status"] == "running":
        raise HTTPException(status_code=202, detail="Pipeline is still running. Try again shortly.")

    if task["status"] == "failed":
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {task.get('error', 'Unknown error')}")

    return ResultResponse(
        task_id=task_id,
        company_name=task["company_name"],
        status=task["status"],
        golden_record_path=task.get("golden_record_path"),
        validation_report_path=task.get("validation_report_path"),
        pytest_report_path=task.get("pytest_report_path"),
        pydantic_report=task.get("pydantic_report"),
        pytest_report=task.get("pytest_report"),
        summary=task.get("summary"),
    )


# ── GET /tasks ────────────────────────────────────────────────
@app.get("/tasks", tags=["Pipeline"])
def list_tasks():
    """List all tasks and their statuses."""
    return {
        "total": len(TASKS),
        "tasks": [
            {
                "task_id":      tid,
                "company_name": t["company_name"],
                "status":       t["status"],
                "started_at":   t["started_at"],
                "coverage_pct": t.get("coverage_pct"),
            }
            for tid, t in TASKS.items()
        ]
    }


# ── GET /result/{task_id}/data ────────────────────────────────
@app.get("/result/{task_id}/data", tags=["Pipeline"])
def get_full_data(task_id: str):
    """
    Get all 163 parameters for a completed task.
    Shows every field and its value directly in Swagger.
    """
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail="Task not found")

    task = TASKS[task_id]

    if task["status"] == "pending":
        raise HTTPException(status_code=202, detail="Pipeline is pending. Try again shortly.")

    if task["status"] == "running":
        raise HTTPException(status_code=202, detail="Pipeline is still running. Try again shortly.")

    if task["status"] == "failed":
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {task.get('error', 'Unknown error')}")

    path = task.get("golden_record_path")
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Output file not found")

    with open(path) as f:
        data = json.load(f)

    pydantic_report = task.get("pydantic_report", {})

    # Split into filled and missing
    filled  = {k: v for k, v in data.items() if v is not None}
    missing = {k: v for k, v in data.items() if v is None}

    return {
        "company_name":  task["company_name"],
        "total_fields":  163,
        "filled_fields": pydantic_report.get("filled_fields", len(filled)),
        "null_fields":   pydantic_report.get("null_fields", len(missing)),
        "coverage_pct":  pydantic_report.get("coverage_pct", 0),
        "filled_parameters":  filled,
        "missing_parameters": list(missing.keys()),
    }