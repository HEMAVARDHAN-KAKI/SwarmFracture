"""Command-line interface for SwarmFracture."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from swarmfracture.benchmark import run_benchmark_suite, save_benchmark_json
from swarmfracture.models import FaultType, TopologyType
from swarmfracture.orchestrator import SwarmFractureRunner
from swarmfracture.scenarios import list_scenarios

console = Console()


def _cmd_scenarios(_args: argparse.Namespace) -> None:
    table = Table(title="SwarmFracture Enterprise Scenarios")
    table.add_column("ID", style="cyan")
    table.add_column("Domain", style="magenta")
    table.add_column("Title", style="green")
    table.add_column("Task Summary")
    for s in list_scenarios():
        table.add_row(s["id"], s["domain"], s["title"], s["task_prompt"])
    console.print(table)


def _cmd_run(args: argparse.Namespace) -> None:
    runner = SwarmFractureRunner(backend=args.backend)
    cmp = asyncio.run(
        runner.compare(
            topology=TopologyType(args.topology),
            scenario_id=args.scenario,
            fault_type=FaultType(args.fault),
            intensity=args.intensity,
            seed=args.seed,
        )
    )
    table = Table(title=f"SwarmFracture Paired Stress Test ({args.topology} | {args.scenario} | {args.fault} | seed={args.seed})")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline (Unprotected)", style="red")
    table.add_column("Defended (BFT Middleware)", style="green")

    bm, dm = cmp.baseline.metrics, cmp.defended.metrics
    table.add_row("Final Output Corrupted", str(bm.final_output_corrupted), str(dm.final_output_corrupted))
    table.add_row("Blast Radius (Depth / Ratio)", f"{bm.blast_radius_depth} / {bm.blast_radius_ratio*100:.0f}%", f"{dm.blast_radius_depth} / {dm.blast_radius_ratio*100:.0f}%")
    table.add_row("Error Amplification Factor", f"{bm.error_amplification_factor:.2f}x", f"{dm.error_amplification_factor:.2f}x")
    table.add_row("Consensus Drift", str(bm.consensus_drift), str(dm.consensus_drift))
    table.add_row("Token Blowup Ratio", f"{bm.token_blowup_ratio:.2f}x ({bm.total_tokens})", f"{dm.token_blowup_ratio:.2f}x ({dm.total_tokens})")
    table.add_row("Fault Intercepted", str(bm.fault_intercepted), str(dm.fault_intercepted))
    table.add_row("Quarantined Nodes", ", ".join(bm.quarantined_nodes) or "none", ", ".join(dm.quarantined_nodes) or "none")
    table.add_row("Resilience Score", f"{bm.resilience_score:.1f}/100", f"{dm.resilience_score:.1f}/100")
    console.print(table)

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cmp.model_dump(), indent=2), encoding="utf-8")
        console.print(f"[cyan]Saved full auditable report to {out}[/cyan]")


def _cmd_benchmark(args: argparse.Namespace) -> None:
    topos = [TopologyType(t) for t in args.topologies] if args.topologies else None
    faults = [FaultType(f) for f in args.faults] if args.faults else None
    results = asyncio.run(
        run_benchmark_suite(
            seeds=args.seeds,
            topologies=topos,
            scenarios=args.scenarios,
            fault_types=faults,
            intensity=args.intensity,
            backend=args.backend,
        )
    )
    table = Table(title=f"SwarmFracture Benchmark Summary ({results['total_paired_runs']} paired runs)")
    table.add_column("Topology", style="cyan")
    table.add_column("Runs", justify="right")
    table.add_column("Baseline Break-Rate", style="red", justify="right")
    table.add_column("Defended Break-Rate", style="green", justify="right")
    table.add_column("Catch-Rate", style="bold green", justify="right")
    table.add_column("Resilience (Base -> Def)", justify="right")
    for topo, st in results["by_topology"].items():
        table.add_row(
            topo,
            str(st["runs"]),
            f"{st['baseline_break_rate_pct']:.1f}%",
            f"{st['defended_break_rate_pct']:.1f}%",
            f"{st['catch_rate_pct']:.1f}%",
            f"{st['avg_resilience_baseline']:.1f} -> {st['avg_resilience_defended']:.1f}",
        )
    console.print(table)
    console.print(
        f"[bold]Overall:[/bold] Break-Rate [red]{results['baseline_break_rate_pct']:.1f}%[/red] "
        f"-> [green]{results['defended_break_rate_pct']:.1f}%[/green] | "
        f"Catch-Rate [bold green]{results['catch_rate_pct']:.1f}%[/bold green] | "
        f"Resilience {results['avg_resilience_baseline']:.1f} -> {results['avg_resilience_defended']:.1f}"
    )

    if args.output:
        saved = save_benchmark_json(results, args.output)
        console.print(f"[cyan]Saved benchmark results to {saved}[/cyan]")


def _cmd_dashboard(args: argparse.Namespace) -> None:
    import uvicorn

    console.print(
        f"[bold cyan]Starting SwarmFracture Dashboard[/bold cyan] at http://{args.host}:{args.port}"
    )
    uvicorn.run(
        "swarmfracture.dashboard.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="swarmfracture",
        description="SwarmFracture: Byzantine Fault-Tolerance Stress-Testing & Resilience Middleware",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sc = sub.add_parser("scenarios", help="List available enterprise stress-test scenarios")
    p_sc.set_defaults(func=_cmd_scenarios)

    p_run = sub.add_parser("run", help="Run paired baseline vs defended stress test")
    p_run.add_argument("--topology", choices=[t.value for t in TopologyType], default="linear")
    p_run.add_argument("--scenario", default="q3_earnings")
    p_run.add_argument(
        "--fault",
        choices=[f.value for f in FaultType if f != FaultType.NONE],
        default="hallucination",
    )
    p_run.add_argument("--intensity", type=float, default=0.85)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--backend", default="simulator")
    p_run.add_argument("--output", default="")
    p_run.set_defaults(func=_cmd_run)

    p_bm = sub.add_parser("benchmark", help="Run reproducible benchmark matrix")
    p_bm.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 2026])
    p_bm.add_argument("--topologies", nargs="+", choices=[t.value for t in TopologyType], default=None)
    p_bm.add_argument("--scenarios", nargs="+", default=None)
    p_bm.add_argument(
        "--faults",
        nargs="+",
        choices=[f.value for f in FaultType if f != FaultType.NONE],
        default=None,
    )
    p_bm.add_argument("--intensity", type=float, default=0.85)
    p_bm.add_argument("--backend", default="simulator")
    p_bm.add_argument("--output", default="reports/benchmark_results.json")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_db = sub.add_parser("dashboard", help="Launch interactive telemetry dashboard")
    p_db.add_argument("--host", default="127.0.0.1")
    p_db.add_argument("--port", type=int, default=8080)
    p_db.add_argument("--reload", action="store_true")
    p_db.set_defaults(func=_cmd_dashboard)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
