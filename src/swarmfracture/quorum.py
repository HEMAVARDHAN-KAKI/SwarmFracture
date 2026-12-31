"""Semantic Quorum verification and Loop/Token Circuit Breaker."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from swarmfracture.models import AgentMessage, MiddlewareConfig, QuorumRecord
from swarmfracture.trust import TrustRegistry
from swarmfracture.verification import EntailmentGate


class SemanticQuorum:
    """Enforces k-of-n independent semantic agreement across worker outputs."""

    def __init__(self, gate: EntailmentGate, config: MiddlewareConfig) -> None:
        self.gate = gate
        self.config = config

    def resolve(
        self,
        step_name: str,
        candidates: list[AgentMessage],
        trust_registry: TrustRegistry,
        agreement_threshold: float = 0.38,
    ) -> tuple[AgentMessage, QuorumRecord]:
        """Select a consensus message supported by at least k-of-n workers."""
        if not candidates:
            raise ValueError("SemanticQuorum requires at least one candidate message")

        n = len(candidates)
        matrix: list[list[float]] = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            matrix[i][i] = 1.0
            for j in range(i + 1, n):
                score = self.gate.pair_agreement(candidates[i].content, candidates[j].content)
                matrix[i][j] = score
                matrix[j][i] = score

        # Score each candidate by how many peers agree with it, weighted by trust score.
        clusters: list[tuple[int, float, int, list[int]]] = []
        for i in range(n):
            supporters = [j for j in range(n) if matrix[i][j] >= agreement_threshold]
            trust_w = sum(trust_registry.get_score(candidates[j].sender) for j in supporters)
            avg_agree = sum(matrix[i][j] for j in supporters) / max(len(supporters), 1)
            clusters.append((len(supporters), trust_w * (0.5 + 0.5 * avg_agree), i, supporters))

        clusters.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_count, _, best_idx, best_supporters = clusters[0]
        selected = candidates[best_idx]

        required = min(self.config.quorum_required, n)
        achieved = best_count >= required
        dissenters = [
            candidates[j].sender for j in range(n) if j not in best_supporters
        ]

        # Penalize dissenters when a clear majority quorum exists
        if achieved and dissenters:
            for agent_id in dissenters:
                trust_registry.quarantine(
                    agent_id,
                    reason=f"Outvoted by {best_count}/{n} semantic quorum at '{step_name}'",
                    penalty=0.35,
                )

        record = QuorumRecord(
            step_name=step_name,
            candidates=[m.sender for m in candidates],
            voters=[m.sender for m in candidates],
            selected_agent=selected.sender,
            agreement_count=best_count,
            required=required,
            agreement_matrix=[[round(v, 3) for v in row] for row in matrix],
            consensus_achieved=achieved,
            dissenting_agents=dissenters,
        )
        return selected, record


class CircuitBreaker:
    """Terminates repetitive argument loops and enforces token budgets."""

    def __init__(self, gate: EntailmentGate, config: MiddlewareConfig) -> None:
        self.gate = gate
        self.config = config
        self._fingerprints: Counter[str] = Counter()
        self._recent_texts: list[tuple[str, str]] = []
        self.total_tokens: int = 0
        self.loop_count: int = 0
        self.triggered: bool = False
        self.trigger_reason: str = ""

    @staticmethod
    def _fingerprint(text: str) -> str:
        normalized = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", text.lower())).strip()
        return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]

    def inspect(self, message: AgentMessage) -> tuple[bool, str]:
        """Inspect a message before dispatch. Returns (should_break, reason).

        Distinguishes cross-hop argument loops (same sender repeating or ping-pong
        across hops) from healthy same-hop peer agreement in Star/Mesh quorums.
        """
        self.total_tokens += message.token_count

        content_fp = self._fingerprint(message.content)
        sender_fp = f"{message.sender}:{content_fp}"
        self._fingerprints[sender_fp] += 1
        if self._fingerprints[sender_fp] >= self.config.max_loop_repeats:
            self.loop_count += 1
            self.triggered = True
            self.trigger_reason = (
                f"Repetitive loop detected from '{message.sender}' "
                f"(repeat #{self._fingerprints[sender_fp]} of identical claim)"
            )
            return True, self.trigger_reason

        # Detect cross-hop ping-pong (different hop repeating near-identical claim)
        cross_hop_repeats = 0
        for prev_hop, prev_sender, prev_text in self._recent_texts[-6:]:
            if prev_hop < message.hop and self.gate.similarity(prev_text, message.content) >= 0.90:
                if prev_sender != message.sender or prev_text == message.content:
                    cross_hop_repeats += 1

        self._recent_texts.append((message.hop, message.sender, message.content))

        if cross_hop_repeats >= self.config.max_loop_repeats:
            self.loop_count += 1
            self.triggered = True
            self.trigger_reason = (
                f"Cross-hop argument loop detected involving '{message.sender}' "
                f"({cross_hop_repeats} near-identical ping-pong turns)"
            )
            return True, self.trigger_reason

        if self.total_tokens > self.config.max_tokens_budget:
            self.triggered = True
            self.trigger_reason = (
                f"Token budget exceeded ({self.total_tokens} > {self.config.max_tokens_budget})"
            )
            return True, self.trigger_reason

        return False, ""
