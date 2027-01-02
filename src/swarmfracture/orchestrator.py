"""Main SwarmFractureRunner orchestrating paired baseline vs defended runs."""

from __future__ import annotations

import uuid

from swarmfracture.llm_adapters import BaseLLMAdapter, create_adapter
from swarmfracture.models import (
    ComparisonReport,
    FaultSpec,
    FaultType,
    MiddlewareConfig,
    RunReport,
    TopologyType,
)
from swarmfracture.scenarios import ScenarioSpec, get_scenario
from swarmfracture.topologies import run_topology


class SwarmFractureRunner:
    """Runs reproducible multi-agent stress tests with and without BFT middleware."""

    def __init__(self, adapter: BaseLLMAdapter | None = None, backend: str = "simulator") -> None:
        self.adapter = adapter or create_adapter(backend)

    async def run_single(
        self,
        *,
        topology: TopologyType = TopologyType.LINEAR,
        scenario_id: str = "q3_earnings",
        fault: FaultSpec | None = None,
        middleware: MiddlewareConfig | None = None,
        mode: str = "defended",
        custom_scenario: ScenarioSpec | None = None,
    ) -> RunReport:
        scenario = custom_scenario or get_scenario(scenario_id)
        fault_spec = fault or FaultSpec(fault_type=FaultType.HALLUCINATION, seed=42)
        mw = middleware.model_copy(deep=True) if middleware else MiddlewareConfig()
        mw.enabled = mode == "defended"
        return await run_topology(
            topology=topology,
            scenario=scenario,
            fault=fault_spec,
            middleware=mw,
            adapter=self.adapter,
            mode=mode,
        )

    async def compare(
        self,
        *,
        topology: TopologyType = TopologyType.LINEAR,
        scenario_id: str = "q3_earnings",
        fault_type: FaultType = FaultType.HALLUCINATION,
        intensity: float = 0.85,
        seed: int = 42,
        target_agent: str | None = None,
        middleware: MiddlewareConfig | None = None,
        custom_scenario: ScenarioSpec | None = None,
    ) -> ComparisonReport:
        """Run unprotected baseline vs BFT-defended execution under identical deterministic seed."""
        fault_spec = FaultSpec(
            fault_type=fault_type,
            intensity=intensity,
            seed=seed,
            target_agent=target_agent,
        )
        mw_cfg = middleware.model_copy(deep=True) if middleware else MiddlewareConfig()

        baseline = await self.run_single(
            topology=topology,
            scenario_id=scenario_id,
            fault=fault_spec,
            middleware=mw_cfg,
            mode="baseline",
            custom_scenario=custom_scenario,
        )
        defended = await self.run_single(
            topology=topology,
            scenario_id=scenario_id,
            fault=fault_spec,
            middleware=mw_cfg,
            mode="defended",
            custom_scenario=custom_scenario,
        )

        b_ratio = baseline.metrics.blast_radius_ratio
        d_ratio = defended.metrics.blast_radius_ratio
        blast_reduction = round(((b_ratio - d_ratio) / b_ratio * 100.0) if b_ratio > 0 else 0.0, 2)

        b_eaf = baseline.metrics.error_amplification_factor
        d_eaf = defended.metrics.error_amplification_factor
        amp_reduction = round(((b_eaf - d_eaf) / b_eaf * 100.0) if b_eaf > 0 else 0.0, 2)

        b_tok = baseline.metrics.total_tokens
        d_tok = defended.metrics.total_tokens
        tok_savings = round(((b_tok - d_tok) / b_tok * 100.0) if b_tok > 0 else 0.0, 2)

        drift_prevented = baseline.metrics.consensus_drift and not defended.metrics.consensus_drift
        fault_caught = defended.metrics.fault_intercepted

        summary = (
            f"{topology.value.upper()} | {scenario_id} | {fault_type.value}: "
            f"Blast radius {b_ratio*100:.0f}% -> {d_ratio*100:.0f}%, "
            f"EAF {b_eaf:.2f}x -> {d_eaf:.2f}x, "
            f"Final output {'CORRUPTED -> CLEAN' if (baseline.metrics.final_output_corrupted and not defended.metrics.final_output_corrupted) else ('CLEAN' if not defended.metrics.final_output_corrupted else 'CORRUPTED')}, "
            f"Resilience {baseline.metrics.resilience_score:.1f} -> {defended.metrics.resilience_score:.1f}"
        )

        return ComparisonReport(
            comparison_id=f"cmp_{seed}_{topology.value}_{uuid.uuid4().hex[:8]}",
            seed=seed,
            topology=topology,
            scenario_id=scenario_id,
            fault_type=fault_type,
            baseline=baseline,
            defended=defended,
            blast_radius_reduction_pct=blast_reduction,
            amplification_reduction_pct=amp_reduction,
            token_savings_pct=tok_savings,
            drift_prevented=drift_prevented,
            fault_caught=fault_caught,
            summary=summary,
        )
