"""FastAPI server powering the SwarmFracture interactive dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from swarmfracture.audit import verify_trace_chain
from swarmfracture.benchmark import run_benchmark_suite
from swarmfracture.models import FaultType, MiddlewareConfig, TopologyType, TraceEvent
from swarmfracture.orchestrator import SwarmFractureRunner
from swarmfracture.scenarios import build_custom_scenario, list_scenarios

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="SwarmFracture Dashboard",
    description="Byzantine Fault-Tolerance Stress-Testing and Resilience Middleware for Multi-Agent GenAI",
    version="0.1.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RunRequest(BaseModel):
    topology: TopologyType = TopologyType.LINEAR
    scenario_id: str = "q3_earnings"
    fault_type: FaultType = FaultType.HALLUCINATION
    intensity: float = Field(default=0.85, ge=0.0, le=1.0)
    seed: int = 42
    backend: str = "simulator"
    trust_threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    entailment_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    custom_task: str | None = None
    custom_source: str | None = None


class BenchmarkRequest(BaseModel):
    seeds: list[int] = Field(default_factory=lambda: [42, 101])
    intensity: float = Field(default=0.85, ge=0.0, le=1.0)
    backend: str = "simulator"


class AuditVerifyRequest(BaseModel):
    trace: list[TraceEvent]
    audit_root_hash: str | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "swarmfracture"}


@app.get("/api/metadata")
async def metadata() -> dict[str, Any]:
    return {
        "topologies": [t.value for t in TopologyType],
        "fault_types": [f.value for f in FaultType if f != FaultType.NONE],
        "scenarios": list_scenarios(),
        "backends": ["simulator", "gemini", "openai", "anthropic"],
    }


@app.post("/api/run")
async def run_comparison(req: RunRequest) -> JSONResponse:
    try:
        runner = SwarmFractureRunner(backend=req.backend)
        mw = MiddlewareConfig(
            trust_threshold=req.trust_threshold,
            entailment_threshold=req.entailment_threshold,
        )
        custom_sc = None
        if req.scenario_id == "custom" or (req.custom_task and req.custom_source):
            custom_sc = build_custom_scenario(
                task_prompt=req.custom_task or "",
                source_text=req.custom_source or "",
            )
        report = await runner.compare(
            topology=req.topology,
            scenario_id=req.scenario_id,
            fault_type=req.fault_type,
            intensity=req.intensity,
            seed=req.seed,
            middleware=mw,
            custom_scenario=custom_sc,
        )
        return JSONResponse(content=report.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/benchmark")
async def run_benchmark(req: BenchmarkRequest) -> JSONResponse:
    try:
        results = await run_benchmark_suite(
            seeds=req.seeds,
            intensity=req.intensity,
            backend=req.backend,
        )
        # Omit giant raw runs array in summary endpoint to keep response crisp
        compact = {k: v for k, v in results.items() if k != "runs"}
        compact["sample_runs"] = results.get("runs", [])[:24]
        return JSONResponse(content=compact)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/audit/verify")
async def verify_audit(req: AuditVerifyRequest) -> dict[str, Any]:
    valid, checked, reason = verify_trace_chain(req.trace, expected_root=req.audit_root_hash)
    return {"valid": valid, "checked_events": checked, "reason": reason}
