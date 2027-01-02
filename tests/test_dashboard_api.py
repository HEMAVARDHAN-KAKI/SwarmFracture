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


def test_dashboard_custom_scenario_run() -> None:
    resp = client.post(
        "/api/run",
        json={
            "topology": "linear",
            "scenario_id": "custom",
            "fault_type": "hallucination",
            "intensity": 0.85,
            "seed": 42,
            "backend": "simulator",
            "custom_task": "Summarize Q4 liquidity and covenant compliance.",
            "custom_source": "Q4 cash reserves stood at $18.5M with zero covenant breaches and 14% YoY growth.",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["scenario_id"] == "custom"
    assert body["fault_caught"] is True
    assert body["defended"]["metrics"]["final_output_corrupted"] is False


def test_dashboard_custom_scenario_requires_inputs() -> None:
    resp = client.post(
        "/api/run",
        json={
            "topology": "linear",
            "scenario_id": "custom",
            "fault_type": "hallucination",
            "custom_task": "",
            "custom_source": "",
        },
    )
    assert resp.status_code == 400
