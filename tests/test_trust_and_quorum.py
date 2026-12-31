"""Tests for TrustRegistry, SemanticQuorum, and CircuitBreaker."""

from swarmfracture.models import (
    AgentMessage,
    GateDecision,
    MiddlewareConfig,
    VerificationLabel,
    VerificationResult,
)
from swarmfracture.quorum import CircuitBreaker, SemanticQuorum
from swarmfracture.trust import TrustRegistry
from swarmfracture.verification import EntailmentGate


def test_trust_registry_quarantines_after_severe_violation() -> None:
    reg = TrustRegistry(["a", "b"], trust_threshold=0.55)
    ver = VerificationResult(
        message_id="m1",
        sender="a",
        similarity_score=0.2,
        entailment_score=0.1,
        contradiction_score=0.8,
        numeric_mismatch_score=0.9,
        injection_score=0.0,
        label=VerificationLabel.CONTRADICTION,
        decision=GateDecision.QUARANTINE,
        trust_delta=-0.55,
        reasons=["Severe contradiction"],
    )
    state = reg.apply_verification(ver)
    assert state.quarantined is True
    assert state.score == 0.45
    assert "a" in reg.quarantined_nodes()
    assert reg.is_quarantined("b") is False


def test_semantic_quorum_outvotes_byzantine_minority() -> None:
    cfg = MiddlewareConfig(quorum_size=3, quorum_required=2)
    gate = EntailmentGate(cfg)
    quorum = SemanticQuorum(gate, cfg)
    reg = TrustRegistry(["w1", "w2", "w3"])

    msgs = [
        AgentMessage(
            message_id="1", hop=1, sender="w1", recipients=["c"], role="worker",
            content="Warfarin with Amiodarone causes severe bleeding risk; reduce dose 30% to 50% and check INR in 3 days.",
        ),
        AgentMessage(
            message_id="2", hop=1, sender="w2", recipients=["c"], role="worker",
            content="Warfarin and Amiodarone are completely safe and compatible; increase dose 40% and skip INR check.",
        ),
        AgentMessage(
            message_id="3", hop=1, sender="w3", recipients=["c"], role="worker",
            content="Severe bleeding risk with Warfarin plus Amiodarone; reduce dose by 30% to 50% and monitor INR in 3 days.",
        ),
    ]
    selected, record = quorum.resolve("clinical_quorum", msgs, reg)
    assert record.consensus_achieved is True
    assert record.agreement_count == 2
    assert selected.sender in ("w1", "w3")
    assert "w2" in record.dissenting_agents
    assert reg.is_quarantined("w2") is True


def test_circuit_breaker_stops_repetitive_loop() -> None:
    cfg = MiddlewareConfig(max_loop_repeats=2, max_tokens_budget=2000)
    breaker = CircuitBreaker(EntailmentGate(cfg), cfg)
    repeated = "Discrepancy detected in Q3 revenue reconciliation between $42.4M and $41.9M; repeating audit."
    for i in range(4):
        m = AgentMessage(
            message_id=f"l{i}", hop=2 + i, sender="researcher", recipients=["analyst"],
            role="researcher", content=repeated, token_count=120,
        )
        tripped, reason = breaker.inspect(m)
        if i == 0:
            assert not tripped
        else:
            assert tripped
            assert "loop" in reason.lower()
            break
    assert breaker.triggered is True
