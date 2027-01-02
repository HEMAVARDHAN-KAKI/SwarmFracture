"""Tamper-evident SHA-256 hash-chaining for SwarmFracture trace & provenance audits."""

from __future__ import annotations

import hashlib
import json

from swarmfracture.models import TraceEvent

GENESIS_HASH = "0" * 64


def compute_event_hash(event: TraceEvent, prev_hash: str) -> str:
    """Compute deterministic SHA-256 digest for a TraceEvent linked to prev_hash."""
    payload = {
        "step": event.step,
        "hop": event.hop,
        "event_type": event.event_type,
        "sender": event.sender,
        "recipients": event.recipients,
        "summary": event.summary,
        "decision": event.decision.value if event.decision else None,
        "trust_score": event.trust_score,
        "fault_active": event.fault_active,
        "severity": event.severity,
        "prev_hash": prev_hash,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def seal_trace(trace: list[TraceEvent]) -> str:
    """Hash-chain all TraceEvents in place and return the final audit root hash."""
    prev = GENESIS_HASH
    for event in trace:
        event.prev_hash = prev
        event.event_hash = compute_event_hash(event, prev)
        prev = event.event_hash
    return prev


def verify_trace_chain(
    trace: list[TraceEvent],
    expected_root: str | None = None,
) -> tuple[bool, int, str]:
    """Verify SHA-256 hash chain integrity across all TraceEvents."""
    prev = GENESIS_HASH
    for idx, event in enumerate(trace):
        if event.prev_hash != prev:
            return False, idx, f"Broken prev_hash link at step {event.step} (index {idx})"
        recomputed = compute_event_hash(event, prev)
        if event.event_hash != recomputed:
            return False, idx, f"Hash mismatch at step {event.step} (index {idx})"
        prev = event.event_hash

    if expected_root is not None and expected_root != prev:
        return False, len(trace), "Final audit_root_hash does not match trace chain tip"

    return True, len(trace), f"All {len(trace)} trace events verified against SHA-256 chain"
