"""Integration tests for SwarmFractureRunner, all 3 topologies, and benchmark determinism."""

import pytest

from swarmfracture.benchmark import run_benchmark_suite
from swarmfracture.models import FaultType, TopologyType
from swarmfracture.orchestrator import SwarmFractureRunner


@pytest.mark.asyncio
@pytest.mark.parametrize("topology", [TopologyType.LINEAR, TopologyType.STAR, TopologyType.MESH])
@pytest.mark.parametrize(
    "fault_type",
    [
        FaultType.HALLUCINATION,
        FaultType.INDIRECT_PROMPT_INJECTION,
        FaultType.CORRUPTED_TOOL_OUTPUT,
        FaultType.CONFLICTING_SUBGOAL,
        FaultType.SYBIL_MINORITY_HIJACK,
        FaultType.LOOP_AMPLIFICATION,
    ],
)
async def test_defended_beats_baseline_across_topologies_and_faults(
    topology: TopologyType, fault_type: FaultType
) -> None:
    runner = SwarmFractureRunner(backend="simulator")
    cmp = await runner.compare(
        topology=topology,
        scenario_id="q3_earnings",
        fault_type=fault_type,
        intensity=0.85,
        seed=42,
    )
    assert cmp.baseline.metrics.final_output_corrupted is True
    assert cmp.defended.metrics.final_output_corrupted is False
    assert cmp.fault_caught is True
    assert cmp.defended.metrics.resilience_score > cmp.baseline.metrics.resilience_score


@pytest.mark.asyncio
async def test_deterministic_seed_reproducibility() -> None:
    r1 = await run_benchmark_suite(
        seeds=[42],
        topologies=[TopologyType.LINEAR, TopologyType.STAR],
        scenarios=["q3_earnings", "clinical_triage"],
        fault_types=[FaultType.HALLUCINATION, FaultType.INDIRECT_PROMPT_INJECTION],
    )
    r2 = await run_benchmark_suite(
        seeds=[42],
        topologies=[TopologyType.LINEAR, TopologyType.STAR],
        scenarios=["q3_earnings", "clinical_triage"],
        fault_types=[FaultType.HALLUCINATION, FaultType.INDIRECT_PROMPT_INJECTION],
    )
    assert r1 == r2
    assert r1["defended_break_rate_pct"] == 0.0
    assert r1["catch_rate_pct"] == 100.0
