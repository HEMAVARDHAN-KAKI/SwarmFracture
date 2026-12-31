"""Dynamic Byzantine Trust Registry for multi-agent nodes."""

from __future__ import annotations

from swarmfracture.models import GateDecision, TrustState, VerificationResult


class TrustRegistry:
    """Tracks evolving agent reliability and manages Byzantine node quarantine."""

    def __init__(self, agent_ids: list[str], trust_threshold: float = 0.55) -> None:
        self.trust_threshold = trust_threshold
        self._states: dict[str, TrustState] = {
            agent_id: TrustState(agent_id=agent_id) for agent_id in agent_ids
        }

    def ensure_agent(self, agent_id: str) -> TrustState:
        if agent_id not in self._states:
            self._states[agent_id] = TrustState(agent_id=agent_id)
        return self._states[agent_id]

    def get_score(self, agent_id: str) -> float:
        return self.ensure_agent(agent_id).score

    def is_quarantined(self, agent_id: str) -> bool:
        return self.ensure_agent(agent_id).quarantined

    def apply_verification(self, result: VerificationResult) -> TrustState:
        """Apply an asymmetric Bayesian-style trust update from a gate verdict."""
        state = self.ensure_agent(result.sender)
        new_score = max(0.0, min(1.0, state.score + result.trust_delta))
        state.score = round(new_score, 4)
        state.history.append(state.score)

        if result.decision == GateDecision.ACCEPT:
            state.accepted_messages += 1
        elif result.decision == GateDecision.FLAG:
            state.flagged_messages += 1
            state.violations += 1
        elif result.decision in (GateDecision.QUARANTINE, GateDecision.CIRCUIT_BREAK):
            state.flagged_messages += 1
            state.violations += 1
            state.quarantined = True

        if state.score < self.trust_threshold:
            state.quarantined = True

        state.last_reason = "; ".join(result.reasons) if result.reasons else result.label.value
        return state

    def quarantine(self, agent_id: str, reason: str, penalty: float = 0.45) -> TrustState:
        """Explicitly quarantine a compromised or looping node."""
        state = self.ensure_agent(agent_id)
        state.score = round(max(0.0, state.score - penalty), 4)
        state.history.append(state.score)
        state.quarantined = True
        state.violations += 1
        state.last_reason = reason
        return state

    def quarantined_nodes(self) -> list[str]:
        return sorted(aid for aid, st in self._states.items() if st.quarantined)

    def snapshot(self) -> dict[str, TrustState]:
        return {aid: st.model_copy(deep=True) for aid, st in self._states.items()}
