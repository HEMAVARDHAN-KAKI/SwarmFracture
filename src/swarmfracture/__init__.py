"""SwarmFracture: Byzantine Fault-Tolerance Stress-Testing & Resilience Middleware."""

from swarmfracture.langgraph_engine import is_langgraph_available, run_linear_langgraph
from swarmfracture.models import (
    AgentMessage,
    Claim,
    ComparisonReport,
    FaultSpec,
    FaultType,
    MiddlewareConfig,
    RunMetrics,
    RunReport,
    TopologyType,
    TrustState,
)
from swarmfracture.orchestrator import SwarmFractureRunner
from swarmfracture.provenance import ClaimProvenanceDAG
from swarmfracture.quorum import CircuitBreaker, SemanticQuorum
from swarmfracture.trust import TrustRegistry
from swarmfracture.verification import EntailmentGate

__all__ = [
    "AgentMessage",
    "CircuitBreaker",
    "Claim",
    "ClaimProvenanceDAG",
    "ComparisonReport",
    "EntailmentGate",
    "FaultSpec",
    "FaultType",
    "MiddlewareConfig",
    "RunMetrics",
    "RunReport",
    "SemanticQuorum",
    "SwarmFractureRunner",
    "TopologyType",
    "TrustRegistry",
    "TrustState",
    "is_langgraph_available",
    "run_linear_langgraph",
]

__version__ = "0.1.0"
