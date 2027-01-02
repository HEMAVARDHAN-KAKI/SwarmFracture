from __future__ import annotations

from fastapi.testclient import TestClient

from dashboard.app import app
from swarmfracture.audit import seal_trace, verify_trace_chain
from swarmfracture.models import GateDecision, TraceEvent

client = TestClient(app)


def test_trace_hash_chain_detects_tampering() -> None:
    events = [
        TraceEvent(step=1, hop=1, event_type="verified_pass", sender="planner", summary="Plan OK", decision=GateDecision.ACCEPT),
        TraceEvent(step=2, hop=2, event_type="quarantine", sender="researcher", summary="Blocked", decision=GateDecision.QUARANTINE, fault_active=True, severity=0.8),
    ]
    root = seal_trace(events)
    valid, count, _ = verify_trace_chain(events, expected_root=root)
    assert valid is True
    assert count == 2

    # Tamper with summary
    events[0].summary = "Tampered summary"
    valid_after, _, reason = verify_trace_chain(events, expected_root=root)
    assert valid_after is False
    assert "Hash mismatch" in reason


def test_dashboard_audit_verify_endpoint() -> None:
    run_resp = client.post(
        "/api/run",
        json={"topology": "linear", "scenario_id": "q3_earnings", "fault_type": "hallucination", "seed": 42},
    )
    assert run_resp.status_code == 200
    defended = run_resp.json()["defended"]
    assert defended["audit_root_hash"]

    verify_resp = client.post(
        "/api/audit/verify",
        json={"trace": defended["trace"], "audit_root_hash": defended["audit_root_hash"]},
    )
    assert verify_resp.status_code == 200
    assert verify_resp.json()["valid"] is True
