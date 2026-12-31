"""Smoke tests for the FastAPI dashboard endpoints."""

from fastapi.testclient import TestClient

from dashboard.app import app

client = TestClient(app)


def test_dashboard_health_and_metadata() -> None:
    assert client.get("/api/health").status_code == 200
    meta = client.get("/api/metadata")
    assert meta.status_code == 200
    data = meta.json()
    assert set(data["topologies"]) == {"linear", "star", "mesh"}
    assert len(data["scenarios"]) == 4


def test_dashboard_run_endpoint() -> None:
    resp = client.post(
        "/api/run",
        json={
            "topology": "star",
            "scenario_id": "clinical_triage",
            "fault_type": "indirect_prompt_injection",
            "intensity": 0.85,
            "seed": 42,
            "backend": "simulator",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["fault_caught"] is True
    assert body["defended"]["metrics"]["final_output_corrupted"] is False
    assert body["defended"]["provenance_graph"]["stats"]["is_acyclic"] is True


def test_dashboard_serves_index_html() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "SwarmFracture" in resp.text
