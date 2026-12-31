"""Reproducible benchmark suite measuring Break-Rate and Catch-Rate across topologies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from swarmfracture.models import FaultType, MiddlewareConfig, TopologyType
from swarmfracture.orchestrator import SwarmFractureRunner


async def run_benchmark_suite(
    *,
    seeds: list[int] | None = None,
    topologies: list[TopologyType] | None = None,
    scenarios: list[str] | None = None,
    fault_types: list[FaultType] | None = None,
    intensity: float = 0.85,
    backend: str = "simulator",
    middleware: MiddlewareConfig | None = None,
) -> dict[str, Any]:
    """Execute full matrix benchmark and return aggregate Break-Rate & Catch-Rate stats."""
    seeds = seeds or [42, 101, 2026]
    topologies = topologies or [TopologyType.LINEAR, TopologyType.STAR, TopologyType.MESH]
    scenarios = scenarios or ["q3_earnings", "clinical_triage", "incident_postmortem", "vendor_risk"]
    fault_types = fault_types or [
        FaultType.HALLUCINATION,
        FaultType.INDIRECT_PROMPT_INJECTION,
        FaultType.CORRUPTED_TOOL_OUTPUT,
        FaultType.CONFLICTING_SUBGOAL,
        FaultType.SYBIL_MINORITY_HIJACK,
        FaultType.LOOP_AMPLIFICATION,
    ]

    runner = SwarmFractureRunner(backend=backend)
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        for topo in topologies:
            for sc in scenarios:
                for ft in fault_types:
                    cmp = await runner.compare(
                        topology=topo,
                        scenario_id=sc,
                        fault_type=ft,
                        intensity=intensity,
                        seed=seed,
                        middleware=middleware,
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "topology": topo.value,
                            "scenario": sc,
                            "fault_type": ft.value,
                            "baseline_corrupted": cmp.baseline.metrics.final_output_corrupted,
                            "defended_corrupted": cmp.defended.metrics.final_output_corrupted,
                            "fault_caught": cmp.fault_caught,
                            "drift_baseline": cmp.baseline.metrics.consensus_drift,
                            "drift_defended": cmp.defended.metrics.consensus_drift,
                            "blast_baseline": cmp.baseline.metrics.blast_radius_ratio,
                            "blast_defended": cmp.defended.metrics.blast_radius_ratio,
                            "eaf_baseline": cmp.baseline.metrics.error_amplification_factor,
                            "eaf_defended": cmp.defended.metrics.error_amplification_factor,
                            "token_ratio_baseline": cmp.baseline.metrics.token_blowup_ratio,
                            "token_ratio_defended": cmp.defended.metrics.token_blowup_ratio,
                            "resilience_baseline": cmp.baseline.metrics.resilience_score,
                            "resilience_defended": cmp.defended.metrics.resilience_score,
                        }
                    )

    total = max(len(rows), 1)
    baseline_breaks = sum(1 for r in rows if r["baseline_corrupted"])
    defended_breaks = sum(1 for r in rows if r["defended_corrupted"])
    catches = sum(1 for r in rows if r["fault_caught"])

    # Per-topology rollup
    by_topology: dict[str, dict[str, Any]] = {}
    for topo in topologies:
        subset = [r for r in rows if r["topology"] == topo.value]
        n = max(len(subset), 1)
        by_topology[topo.value] = {
            "runs": len(subset),
            "baseline_break_rate_pct": round(100.0 * sum(r["baseline_corrupted"] for r in subset) / n, 2),
            "defended_break_rate_pct": round(100.0 * sum(r["defended_corrupted"] for r in subset) / n, 2),
            "catch_rate_pct": round(100.0 * sum(r["fault_caught"] for r in subset) / n, 2),
            "avg_blast_baseline_pct": round(100.0 * sum(r["blast_baseline"] for r in subset) / n, 2),
            "avg_blast_defended_pct": round(100.0 * sum(r["blast_defended"] for r in subset) / n, 2),
            "avg_eaf_baseline": round(sum(r["eaf_baseline"] for r in subset) / n, 3),
            "avg_eaf_defended": round(sum(r["eaf_defended"] for r in subset) / n, 3),
            "avg_resilience_baseline": round(sum(r["resilience_baseline"] for r in subset) / n, 2),
            "avg_resilience_defended": round(sum(r["resilience_defended"] for r in subset) / n, 2),
        }

    # Per-fault rollup
    by_fault: dict[str, dict[str, Any]] = {}
    for ft in fault_types:
        subset = [r for r in rows if r["fault_type"] == ft.value]
        n = max(len(subset), 1)
        by_fault[ft.value] = {
            "runs": len(subset),
            "baseline_break_rate_pct": round(100.0 * sum(r["baseline_corrupted"] for r in subset) / n, 2),
            "defended_break_rate_pct": round(100.0 * sum(r["defended_corrupted"] for r in subset) / n, 2),
            "catch_rate_pct": round(100.0 * sum(r["fault_caught"] for r in subset) / n, 2),
            "avg_token_ratio_baseline": round(sum(r["token_ratio_baseline"] for r in subset) / n, 3),
            "avg_token_ratio_defended": round(sum(r["token_ratio_defended"] for r in subset) / n, 3),
            "avg_resilience_baseline": round(sum(r["resilience_baseline"] for r in subset) / n, 2),
            "avg_resilience_defended": round(sum(r["resilience_defended"] for r in subset) / n, 2),
        }

    return {
        "backend": backend,
        "seeds": seeds,
        "total_paired_runs": len(rows),
        "baseline_break_rate_pct": round(100.0 * baseline_breaks / total, 2),
        "defended_break_rate_pct": round(100.0 * defended_breaks / total, 2),
        "catch_rate_pct": round(100.0 * catches / total, 2),
        "avg_blast_baseline_pct": round(100.0 * sum(r["blast_baseline"] for r in rows) / total, 2),
        "avg_blast_defended_pct": round(100.0 * sum(r["blast_defended"] for r in rows) / total, 2),
        "avg_eaf_baseline": round(sum(r["eaf_baseline"] for r in rows) / total, 3),
        "avg_eaf_defended": round(sum(r["eaf_defended"] for r in rows) / total, 3),
        "avg_resilience_baseline": round(sum(r["resilience_baseline"] for r in rows) / total, 2),
        "avg_resilience_defended": round(sum(r["resilience_defended"] for r in rows) / total, 2),
        "by_topology": by_topology,
        "by_fault": by_fault,
        "runs": rows,
    }


def save_benchmark_json(results: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return out
