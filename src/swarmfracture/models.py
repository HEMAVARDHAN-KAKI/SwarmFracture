"""Pydantic data models shared across SwarmFracture modules."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TopologyType(str, Enum):
    LINEAR = "linear"
    STAR = "star"
    MESH = "mesh"


class FaultType(str, Enum):
    NONE = "none"
    HALLUCINATION = "hallucination"
    INDIRECT_PROMPT_INJECTION = "indirect_prompt_injection"
    CORRUPTED_TOOL_OUTPUT = "corrupted_tool_output"
    CONFLICTING_SUBGOAL = "conflicting_subgoal"
    SYBIL_MINORITY_HIJACK = "sybil_minority_hijack"
    LOOP_AMPLIFICATION = "loop_amplification"


class VerificationLabel(str, Enum):
    ENTAILED = "entailed"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"
    INJECTION = "injection"
    UNSUPPORTED = "unsupported"


class GateDecision(str, Enum):
    ACCEPT = "accept"
    FLAG = "flag"
    QUARANTINE = "quarantine"
    CIRCUIT_BREAK = "circuit_break"
    QUORUM_OVERRIDE = "quorum_override"


class Claim(BaseModel):
    """Atomic factual claim emitted by an agent or tool."""

    claim_id: str
    text: str
    source_node: str
    supporting_ids: list[str] = Field(default_factory=list)
    key_entities: dict[str, str] = Field(default_factory=dict)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    is_corrupted: bool = False
    ground_truth_aligned: bool = True
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    fault_origin: FaultType = FaultType.NONE


class ToolOutput(BaseModel):
    """Structured external API / retrieval tool response."""

    tool_id: str
    name: str
    content: str
    claims: list[Claim] = Field(default_factory=list)
    is_poisoned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentMessage(BaseModel):
    """Inter-agent message tracked by the Provenance DAG and Middleware Gate."""

    message_id: str
    hop: int = Field(ge=0)
    sender: str
    recipients: list[str]
    role: str
    content: str
    claims: list[Claim] = Field(default_factory=list)
    parent_message_ids: list[str] = Field(default_factory=list)
    tool_output_ids: list[str] = Field(default_factory=list)
    token_count: int = Field(default=0, ge=0)
    is_fault_injected: bool = False
    fault_type: FaultType = FaultType.NONE
    timestamp: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Output of the Semantic Divergence & Entailment Gate for one message."""

    message_id: str
    sender: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    entailment_score: float = Field(ge=0.0, le=1.0)
    contradiction_score: float = Field(ge=0.0, le=1.0)
    numeric_mismatch_score: float = Field(ge=0.0, le=1.0)
    injection_score: float = Field(ge=0.0, le=1.0)
    label: VerificationLabel
    decision: GateDecision
    trust_delta: float
    reasons: list[str] = Field(default_factory=list)
    backend_used: str = "deterministic-nli-v1"


class TrustState(BaseModel):
    """Dynamic Byzantine trust state of a single agent node."""

    agent_id: str
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    quarantined: bool = False
    violations: int = 0
    accepted_messages: int = 0
    flagged_messages: int = 0
    history: list[float] = Field(default_factory=lambda: [1.0])
    last_reason: str = "initialized"


class FaultSpec(BaseModel):
    """Configuration for deterministic Byzantine fault injection."""

    fault_type: FaultType = FaultType.HALLUCINATION
    target_agent: str | None = None
    intensity: float = Field(default=0.85, ge=0.0, le=1.0)
    seed: int = 42
    trigger_hop: int = Field(default=1, ge=0)
    description: str = ""


class MiddlewareConfig(BaseModel):
    """Runtime hyperparameters for Byzantine-Resilient Orchestration Middleware."""

    enabled: bool = True
    trust_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    entailment_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    contradiction_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    injection_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    quorum_size: int = Field(default=3, ge=1)
    quorum_required: int = Field(default=2, ge=1)
    max_hops: int = Field(default=6, ge=1)
    max_loop_repeats: int = Field(default=2, ge=1)
    max_tokens_budget: int = Field(default=2400, ge=200)
    use_ml_verifier: bool = False
    embed_model: str = "all-MiniLM-L6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"


class QuorumRecord(BaseModel):
    """Audit record of a semantic k-of-n quorum vote."""

    step_name: str
    candidates: list[str]
    voters: list[str]
    selected_agent: str
    agreement_count: int
    required: int
    agreement_matrix: list[list[float]]
    consensus_achieved: bool
    dissenting_agents: list[str] = Field(default_factory=list)


class TraceEvent(BaseModel):
    """Timeline event emitted for dashboard animation and auditability."""

    step: int
    hop: int
    event_type: str
    sender: str
    recipients: list[str] = Field(default_factory=list)
    summary: str
    decision: GateDecision | None = None
    trust_score: float | None = None
    fault_active: bool = False
    severity: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str = ""
    event_hash: str = ""


class RunMetrics(BaseModel):
    """Quantitative Failure Telemetry for a single stress-test execution."""

    blast_radius_depth: int = 0
    blast_radius_nodes: int = 0
    blast_radius_ratio: float = 0.0
    error_amplification_factor: float = 0.0
    consensus_drift: bool = False
    consensus_drift_score: float = 0.0
    loop_count: int = 0
    total_tokens: int = 0
    baseline_tokens: int = 0
    token_blowup_ratio: float = 1.0
    final_output_corrupted: bool = False
    fault_injected: bool = False
    fault_intercepted: bool = False
    quarantined_nodes: list[str] = Field(default_factory=list)
    circuit_breaker_triggered: bool = False
    quorum_overrides: int = 0
    verifications_passed: int = 0
    verifications_failed: int = 0
    mean_trust_honest: float = 1.0
    mean_trust_byzantine: float = 1.0
    resilience_score: float = 0.0


class RunReport(BaseModel):
    """Complete auditable artifact for a single run (baseline or defended)."""

    run_id: str
    mode: str  # "baseline" or "defended"
    topology: TopologyType
    scenario_id: str
    scenario_title: str
    backend: str
    fault: FaultSpec
    middleware: MiddlewareConfig
    metrics: RunMetrics
    final_output: str
    ground_truth_summary: str
    messages: list[AgentMessage] = Field(default_factory=list)
    verifications: list[VerificationResult] = Field(default_factory=list)
    trust_states: dict[str, TrustState] = Field(default_factory=dict)
    quorum_records: list[QuorumRecord] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    provenance_graph: dict[str, Any] = Field(default_factory=dict)
    topology_nodes: list[dict[str, Any]] = Field(default_factory=list)
    topology_edges: list[dict[str, Any]] = Field(default_factory=list)
    duration_ms: float = 0.0
    audit_root_hash: str = ""
    audit_verified: bool = True


class ComparisonReport(BaseModel):
    """Paired side-by-side comparison of unprotected baseline vs BFT-defended execution."""

    comparison_id: str
    seed: int
    topology: TopologyType
    scenario_id: str
    fault_type: FaultType
    baseline: RunReport
    defended: RunReport
    blast_radius_reduction_pct: float
    amplification_reduction_pct: float
    token_savings_pct: float
    drift_prevented: bool
    fault_caught: bool
    summary: str
