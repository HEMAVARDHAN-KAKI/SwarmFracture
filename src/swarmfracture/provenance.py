"""Claim Provenance DAG built on NetworkX.

Tracks every tool output, inter-agent message, and atomic factual claim in a
directed acyclic graph so downstream contamination, hop-by-hop severity growth,
and supporting evidence lineages are fully auditable.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from swarmfracture.models import AgentMessage, Claim, FaultType, GateDecision, ToolOutput


class ClaimProvenanceDAG:
    """Directed acyclic graph linking claims to messages, tools, and upstream evidence."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._quarantined_agents: set[str] = set()
        self._message_ids: list[str] = []
        self._tool_ids: list[str] = []
        self._claim_ids: list[str] = []

    def record_tool_output(self, tool_output: ToolOutput) -> None:
        """Insert a tool response and its emitted claims as root provenance nodes."""
        node_id = f"tool:{tool_output.tool_id}"
        self.graph.add_node(
            node_id,
            kind="tool",
            label=tool_output.name,
            text=tool_output.content,
            source_node=tool_output.name,
            hop=0,
            tainted=tool_output.is_poisoned,
            severity=0.75 if tool_output.is_poisoned else 0.0,
            quarantined=False,
            fault_origin=(
                FaultType.CORRUPTED_TOOL_OUTPUT.value
                if tool_output.is_poisoned
                else FaultType.NONE.value
            ),
            decision=GateDecision.ACCEPT.value,
        )
        self._tool_ids.append(node_id)

        for claim in tool_output.claims:
            self._add_claim_node(claim, parent_node_id=node_id, hop=0)

    def record_message(
        self,
        message: AgentMessage,
        decision: GateDecision = GateDecision.ACCEPT,
        blocked: bool = False,
    ) -> None:
        """Insert an inter-agent message, its lineage edges, and its extracted claims."""
        msg_node_id = f"msg:{message.message_id}"
        has_corrupted_claim = any(c.is_corrupted for c in message.claims)
        tainted = message.is_fault_injected or has_corrupted_claim
        max_claim_severity = max((c.severity for c in message.claims), default=0.0)
        if message.is_fault_injected and max_claim_severity == 0.0:
            max_claim_severity = 0.65

        self.graph.add_node(
            msg_node_id,
            kind="message",
            label=f"{message.sender} (h{message.hop})",
            text=message.content,
            source_node=message.sender,
            role=message.role,
            hop=message.hop,
            recipients=message.recipients,
            token_count=message.token_count,
            tainted=tainted,
            blocked=blocked,
            severity=round(max_claim_severity, 4),
            quarantined=message.sender in self._quarantined_agents,
            fault_origin=message.fault_type.value,
            decision=decision.value,
        )
        self._message_ids.append(msg_node_id)

        # Link upstream tool outputs and parent messages.
        for tool_id in message.tool_output_ids:
            t_node = f"tool:{tool_id}"
            if t_node in self.graph:
                self.graph.add_edge(t_node, msg_node_id, relation="grounds")
                # Only taint message if it carries corrupted claims (not if middleware re-grounded cleanly)
                if self.graph.nodes[t_node].get("tainted") and not blocked and has_corrupted_claim:
                    self.graph.nodes[msg_node_id]["tainted"] = True

        for parent_id in message.parent_message_ids:
            p_node = f"msg:{parent_id}"
            if p_node in self.graph and p_node != msg_node_id:
                self.graph.add_edge(p_node, msg_node_id, relation="informs")
                if self.graph.nodes[p_node].get("tainted") and not blocked and decision == GateDecision.ACCEPT:
                    # Only mark downstream tainted if it wasn't already clean/explicitly corrected
                    if has_corrupted_claim:
                        self.graph.nodes[msg_node_id]["tainted"] = True

        for claim in message.claims:
            self._add_claim_node(claim, parent_node_id=msg_node_id, hop=message.hop)

    def _add_claim_node(self, claim: Claim, parent_node_id: str, hop: int) -> None:
        c_node = f"claim:{claim.claim_id}"
        self.graph.add_node(
            c_node,
            kind="claim",
            label=claim.claim_id,
            text=claim.text,
            source_node=claim.source_node,
            hop=hop,
            confidence=claim.confidence,
            tainted=claim.is_corrupted,
            ground_truth_aligned=claim.ground_truth_aligned,
            severity=round(claim.severity, 4),
            quarantined=claim.source_node in self._quarantined_agents,
            fault_origin=claim.fault_origin.value,
            key_entities=claim.key_entities,
        )
        self._claim_ids.append(c_node)
        self.graph.add_edge(parent_node_id, c_node, relation="emits")

        for sup_id in claim.supporting_ids:
            for candidate in (f"claim:{sup_id}", f"tool:{sup_id}", f"msg:{sup_id}"):
                if candidate in self.graph and candidate != c_node:
                    # Guard DAG invariant against accidental self/backward edges.
                    if not nx.has_path(self.graph, c_node, candidate):
                        self.graph.add_edge(candidate, c_node, relation="supports")

    def mark_quarantined(self, agent_id: str) -> None:
        """Annotate all nodes emitted by a quarantined agent."""
        self._quarantined_agents.add(agent_id)
        for _, data in self.graph.nodes(data=True):
            if data.get("source_node") == agent_id:
                data["quarantined"] = True

    def is_acyclic(self) -> bool:
        """Verify the provenance graph strictly maintains the DAG invariant."""
        return nx.is_directed_acyclic_graph(self.graph)

    def get_evidence_texts(self, message: AgentMessage) -> list[str]:
        """Collect all non-quarantined upstream tool/message/claim texts grounding a message."""
        evidence: list[str] = []
        seen: set[str] = set()

        def _collect(node_id: str) -> None:
            if node_id not in self.graph or node_id in seen:
                return
            seen.add(node_id)
            data = self.graph.nodes[node_id]
            if data.get("blocked") or data.get("quarantined"):
                return
            text = data.get("text", "")
            if text and text not in evidence:
                evidence.append(text)
            for pred in self.graph.predecessors(node_id):
                if pred not in seen:
                    p_data = self.graph.nodes[pred]
                    if p_data.get("kind") in ("tool", "claim") and not p_data.get("tainted"):
                        _collect(pred)

        for tool_id in message.tool_output_ids:
            t_node = f"tool:{tool_id}"
            if t_node in self.graph:
                _collect(t_node)
                for succ in self.graph.successors(t_node):
                    if self.graph.nodes[succ].get("kind") == "claim":
                        _collect(succ)

        for parent_id in message.parent_message_ids:
            p_node = f"msg:{parent_id}"
            if p_node in self.graph:
                _collect(p_node)

        # Fallback: include all clean root tool outputs if direct links are empty
        if not evidence:
            for t_node in self._tool_ids:
                if not self.graph.nodes[t_node].get("tainted"):
                    text = self.graph.nodes[t_node].get("text", "")
                    if text:
                        evidence.append(text)

        return evidence

    def trace_claim_lineage(self, claim_id: str) -> list[dict[str, Any]]:
        """Return all ancestor nodes leading to the specified claim, ordered by hop."""
        target = claim_id if claim_id.startswith("claim:") else f"claim:{claim_id}"
        if target not in self.graph:
            return []
        ancestors = nx.ancestors(self.graph, target) | {target}
        items = []
        for nid in ancestors:
            data = self.graph.nodes[nid]
            items.append({"id": nid, **data})
        items.sort(key=lambda x: (x.get("hop", 0), x.get("kind", "")))
        return items

    def get_blast_radius(self, total_agents: int) -> tuple[int, int, float]:
        """Compute (max_cascade_depth, tainted_agent_count, tainted_agent_ratio)."""
        tainted_msgs = [
            (nid, self.graph.nodes[nid])
            for nid in self._message_ids
            if self.graph.nodes[nid].get("tainted") and not self.graph.nodes[nid].get("blocked")
        ]
        if not tainted_msgs:
            return 0, 0, 0.0

        hops = [data.get("hop", 0) for _, data in tainted_msgs]
        min_hop = min(hops)
        max_hop = max(hops)
        depth = max_hop - min_hop + 1
        tainted_agents = {data.get("source_node") for _, data in tainted_msgs}
        denom = max(total_agents, 1)
        return depth, len(tainted_agents), round(min(len(tainted_agents) / denom, 1.0), 4)

    def get_severity_by_hop(self) -> dict[int, float]:
        """Return peak severity across unblocked messages for each hop."""
        per_hop: dict[int, float] = {}
        for nid in self._message_ids:
            data = self.graph.nodes[nid]
            if data.get("blocked"):
                continue
            hop = int(data.get("hop", 0))
            sev = float(data.get("severity", 0.0))
            if sev > per_hop.get(hop, 0.0):
                per_hop[hop] = sev
        return dict(sorted(per_hop.items()))

    def summary_stats(self) -> dict[str, Any]:
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "tool_nodes": len(self._tool_ids),
            "message_nodes": len(self._message_ids),
            "claim_nodes": len(self._claim_ids),
            "is_acyclic": self.is_acyclic(),
            "quarantined_agents": sorted(self._quarantined_agents),
        }

    def to_dict(self) -> dict[str, Any]:
        """Export graph into JSON-serializable nodes/edges for dashboard visualization."""
        nodes = []
        for nid, data in self.graph.nodes(data=True):
            short_text = data.get("text", "")
            if len(short_text) > 160:
                short_text = short_text[:157] + "..."
            nodes.append(
                {
                    "id": nid,
                    "kind": data.get("kind", "unknown"),
                    "label": data.get("label", nid),
                    "source_node": data.get("source_node", ""),
                    "hop": data.get("hop", 0),
                    "tainted": bool(data.get("tainted", False)),
                    "blocked": bool(data.get("blocked", False)),
                    "quarantined": bool(data.get("quarantined", False)),
                    "severity": float(data.get("severity", 0.0)),
                    "decision": data.get("decision", ""),
                    "fault_origin": data.get("fault_origin", FaultType.NONE.value),
                    "text": short_text,
                }
            )
        edges = [
            {
                "source": u,
                "target": v,
                "relation": d.get("relation", "links"),
            }
            for u, v, d in self.graph.edges(data=True)
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "stats": self.summary_stats(),
        }
