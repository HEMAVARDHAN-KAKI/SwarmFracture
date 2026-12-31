"""One-command reproducible demo for SwarmFracture."""

from __future__ import annotations

import asyncio
from pathlib import Path

from rich.console import Console
from rich.table import Table

from swarmfracture.benchmark import run_benchmark_suite, save_benchmark_json
from swarmfracture.models import FaultType, TopologyType
from swarmfracture.orchestrator import SwarmFractureRunner

console = Console()


async def main() -> None:
    runner = SwarmFractureRunner(backend="simulator")

    console.rule("[bold cyan]SwarmFracture: Paired Baseline vs BFT-Defended Demo")
    demos = [
        (TopologyType.LINEAR, "q3_earnings", FaultType.HALLUCINATION, 42),
        (TopologyType.STAR, "clinical_triage", FaultType.INDIRECT_PROMPT_INJECTION, 101),
        (TopologyType.MESH, "vendor_risk", FaultType.SYBIL_MINORITY_HIJACK, 2026),
        (TopologyType.LINEAR, "incident_postmortem", FaultType.LOOP_AMPLIFICATION, 42),
    ]
    for topo, sc, ft, seed in demos:
        cmp = await runner.compare(topology=topo, scenario_id=sc, fault_type=ft, seed=seed)
        console.print(f"• {cmp.summary}")

    console.rule("[bold green]Full Reproducible Benchmark (3 seeds × 3 topologies × 4 scenarios × 6 faults)")
    results = await run_benchmark_suite(seeds=[42, 101, 2026], backend="simulator")

    table = Table(title=f"Aggregate Results ({results['total_paired_runs']} paired runs)")
    table.add_column("Topology", style="cyan")
    table.add_column("Baseline Break-Rate", style="red", justify="right")
    table.add_column("Defended Break-Rate", style="green", justify="right")
    table.add_column("Catch-Rate", style="bold green", justify="right")
    table.add_column("Blast Radius (B -> D)", justify="right")
    table.add_column("Resilience (B -> D)", justify="right")
    for topo, st in results["by_topology"].items():
        table.add_row(
            topo,
            f"{st['baseline_break_rate_pct']:.1f}%",
            f"{st['defended_break_rate_pct']:.1f}%",
            f"{st['catch_rate_pct']:.1f}%",
            f"{st['avg_blast_baseline_pct']:.0f}% -> {st['avg_blast_defended_pct']:.0f}%",
            f"{st['avg_resilience_baseline']:.1f} -> {st['avg_resilience_defended']:.1f}",
        )
    console.print(table)
    out = save_benchmark_json(results, Path("reports") / "demo_benchmark.json")
    console.print(
        f"[bold]Overall:[/bold] Break-Rate [red]{results['baseline_break_rate_pct']:.1f}%[/red] "
        f"-> [green]{results['defended_break_rate_pct']:.1f}%[/green] | "
        f"Catch-Rate [bold green]{results['catch_rate_pct']:.1f}%[/bold green] | Saved to {out}"
    )


if __name__ == "__main__":
    asyncio.run(main())
