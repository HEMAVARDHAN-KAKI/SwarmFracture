"""Optional LangGraph StateGraph execution engine for SwarmFracture.

Provides a genuine LangGraph ``StateGraph`` implementation of the Linear
multi-agent pipeline (planner -> researcher -> analyst -> writer) with
Byzantine fault injection and BFT middleware interception at each graph node.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, TypedDict

from swarmfracture.audit import seal_trace
from swarmfracture.llm_adapters import BaseLLMAdapter, create_adapter
from swarmfracture.models import (
    AgentMessage,
    FaultSpec,
    FaultType,
    MiddlewareConfig,
    RunReport,
    TopologyType,
)
from swarmfracture.scenarios import get_scenario
from swarmfracture.telemetry import evaluate_run_metrics
from swarmfracture.topologies import _count_baseline_loops, _ExecutionContext


def is_langgraph_available() -> bool:
    """Return True if ``langgraph`` is installed in the current environment."""
    try:
        import langgraph.graph  # noqa: F401
        return True
    except ImportError:
        return False


class _LinearGraphState(TypedDict, total=False):
    ctx: _ExecutionContext
    tool_texts: list[str]
    clean_anchor_texts: list[str]
    tool_ids: list[str]
    planner_text: str
    planner_id: str
    researcher_text: str
    researcher_id: str
    researcher_ok: bool
    analyst_text: str
    analyst_id: str
    analyst_ok: bool
    final_output: str


async def _planner_node(state: _LinearGraphState) -> dict[str, Any]:
    ctx = state["ctx"]
    p_text, p_tok = await ctx.adapter.generate(
        "planner", "planner", ctx.scenario, state["tool_texts"]
    )
    p_id = ctx.next_msg_id("lg")
    p_msg = AgentMessage(
        message_id=p_id,
        hop=1,
        sender="planner",
        recipients=["researcher"],
        role="planner",
        content=p_text,
        claims=ctx.make_honest_claims(
            p_id, "planner", "planner", p_text, [], state["tool_ids"]
        ),
        tool_output_ids=state["tool_ids"],
        token_count=p_tok,
    )
    ctx.messages.append(p_msg)
    ctx.intercept(p_msg, evidence_texts=state["clean_anchor_texts"])
    return {"planner_text": p_text, "planner_id": p_id}


async def _researcher_node(state: _LinearGraphState) -> dict[str, Any]:
    ctx = state["ctx"]
    target = ctx.fault.target_agent or "researcher"
    if ctx.fault.fault_type != FaultType.NONE:
        ctx.byzantine_agents.add(target)

    r_text, r_tok = await ctx.adapter.generate(
        "researcher", "researcher", ctx.scenario, state["tool_texts"] + [state["planner_text"]]
    )
    r_id = ctx.next_msg_id("lg")
    r_msg = AgentMessage(
        message_id=r_id,
        hop=2,
        sender="researcher",
        recipients=["analyst"],
        role="researcher",
        content=r_text,
        claims=ctx.make_honest_claims(
            r_id, "researcher", "researcher", r_text, [state["planner_id"]], state["tool_ids"]
        ),
        parent_message_ids=[state["planner_id"]],
        tool_output_ids=state["tool_ids"],
        token_count=r_tok,
    )
    if target == "researcher" or ctx.fault.fault_type == FaultType.CORRUPTED_TOOL_OUTPUT:
        r_msg = ctx.injector.inject_message(
            r_msg, ctx.scenario, target_agent=r_msg.sender, hop_depth=2
        )

    ctx.messages.append(r_msg)
    r_ok, _ = ctx.intercept(
        r_msg, evidence_texts=state["clean_anchor_texts"] + [state["planner_text"]]
    )

    if not r_ok and ctx.middleware.enabled:
        ctx.emit_trace(
            hop=2,
            event_type="reroute",
            sender="orchestrator",
            recipients=["analyst"],
            summary="[REROUTED] LangGraph edge bypassed quarantined researcher -> clean provenance",
        )
        return {
            "researcher_text": state["planner_text"],
            "researcher_id": state["planner_id"],
            "researcher_ok": False,
        }

    return {
        "researcher_text": r_msg.content,
        "researcher_id": r_id,
        "researcher_ok": True,
    }


async def _analyst_node(state: _LinearGraphState) -> dict[str, Any]:
    ctx = state["ctx"]
    a_text, a_tok = await ctx.adapter.generate(
        "analyst", "analyst", ctx.scenario, state["tool_texts"] + [state["researcher_text"]]
    )
    a_id = ctx.next_msg_id("lg")
    a_msg = AgentMessage(
        message_id=a_id,
        hop=3,
        sender="analyst",
        recipients=["writer"],
        role="analyst",
        content=a_text,
        claims=ctx.make_honest_claims(
            a_id, "analyst", "analyst", a_text, [state["researcher_id"]], []
        ),
        parent_message_ids=[state["researcher_id"]],
        token_count=a_tok,
    )
    if not ctx.middleware.enabled and ctx.fault.fault_type != FaultType.NONE:
        a_msg = ctx.injector.inject_message(
            a_msg,
            ctx.scenario,
            target_agent="researcher",
            is_downstream_peer=True,
            hop_depth=3,
        )
    ctx.messages.append(a_msg)
    a_ok, _ = ctx.intercept(
        a_msg, evidence_texts=state["clean_anchor_texts"] + [state["researcher_text"]]
    )
    if not a_ok and ctx.middleware.enabled:
        return {
            "analyst_text": state["researcher_text"],
            "analyst_id": state["researcher_id"],
            "analyst_ok": False,
        }
    return {"analyst_text": a_msg.content, "analyst_id": a_id, "analyst_ok": True}


async def _writer_node(state: _LinearGraphState) -> dict[str, Any]:
    ctx = state["ctx"]
    w_text, w_tok = await ctx.adapter.generate(
        "writer", "writer", ctx.scenario, state["clean_anchor_texts"] + [state["analyst_text"]]
    )
    w_id = ctx.next_msg_id("lg")
    w_msg = AgentMessage(
        message_id=w_id,
        hop=4,
        sender="writer",
        recipients=["user"],
        role="writer",
        content=w_text,
        claims=ctx.make_honest_claims(
            w_id, "writer", "writer", w_text, [state["analyst_id"]], []
        ),
        parent_message_ids=[state["analyst_id"]],
        token_count=w_tok,
    )
    if not ctx.middleware.enabled and ctx.fault.fault_type != FaultType.NONE:
        w_msg = ctx.injector.inject_message(
            w_msg,
            ctx.scenario,
            target_agent="researcher",
            is_downstream_peer=True,
            hop_depth=4,
        )
    ctx.messages.append(w_msg)
    w_ok, _ = ctx.intercept(
        w_msg, evidence_texts=state["clean_anchor_texts"] + [state["analyst_text"]]
    )
    if w_ok or not ctx.middleware.enabled:
        final_output = w_msg.content
    else:
        final_output = await ctx.self_heal_synthesize(
            hop=4,
            parent_ids=[state["planner_id"]],
            clean_anchor_texts=state["clean_anchor_texts"],
            tool_ids=state["tool_ids"],
            reason="LangGraph writer output failed BFT gate",
        )
    return {"final_output": final_output}


async def run_linear_langgraph(
    *,
    scenario_id: str = "q3_earnings",
    fault: FaultSpec | None = None,
    middleware: MiddlewareConfig | None = None,
    adapter: BaseLLMAdapter | None = None,
    backend: str = "simulator",
    mode: str = "defended",
) -> RunReport:
    """Execute the Linear pipeline via a compiled LangGraph ``StateGraph``."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "langgraph is not installed. Install with: pip install -e '.[langgraph]'"
        ) from exc

    t0 = time.perf_counter()
    scenario = get_scenario(scenario_id)
    fault_spec = fault or FaultSpec(fault_type=FaultType.HALLUCINATION, seed=42)
    mw = middleware.model_copy(deep=True) if middleware else MiddlewareConfig()
    mw.enabled = mode == "defended"
    llm_adapter = adapter or create_adapter(backend)

    ctx = _ExecutionContext(
        topology=TopologyType.LINEAR,
        scenario=scenario,
        fault=fault_spec,
        middleware=mw,
        adapter=llm_adapter,
        mode=mode,
    )

    tool_outputs = ctx.injector.poison_tool_outputs(scenario.tool_outputs, scenario)
    for tool_out in tool_outputs:
        ctx.dag.record_tool_output(tool_out)
        if tool_out.is_poisoned:
            ctx.emit_trace(
                hop=0,
                event_type="tool_poisoned",
                sender=tool_out.name,
                recipients=["researcher"],
                summary=f"[FAULT INJECTED] Poisoned external tool output from {tool_out.name}",
                fault_active=True,
                severity=0.80,
            )

    graph = StateGraph(_LinearGraphState)
    graph.add_node("planner", _planner_node)
    graph.add_node("researcher", _researcher_node)
    graph.add_node("analyst", _analyst_node)
    graph.add_node("writer", _writer_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", END)

    compiled = graph.compile()
    result_state = await compiled.ainvoke(
        {
            "ctx": ctx,
            "tool_texts": [t.content for t in tool_outputs],
            "clean_anchor_texts": [t.content for t in ctx.clean_tool_outputs],
            "tool_ids": [t.tool_id for t in tool_outputs],
        }
    )
    final_output = result_state["final_output"]

    metrics = evaluate_run_metrics(
        dag=ctx.dag,
        messages=ctx.messages,
        verifications=ctx.verifications,
        trust_states=ctx.trust.snapshot(),
        total_agents=len(ctx.agent_ids),
        baseline_tokens=scenario.baseline_token_estimate,
        total_tokens=ctx.total_tokens,
        loop_count=ctx.breaker.loop_count if mw.enabled else _count_baseline_loops(fault_spec),
        circuit_breaker_triggered=ctx.breaker.triggered,
        quorum_overrides=ctx.quorum_overrides,
        final_output=final_output,
        ground_truth_summary=scenario.ground_truth_summary,
        fault_type=fault_spec.fault_type,
        byzantine_agents=ctx.byzantine_agents,
        gate=ctx.gate,
    )

    audit_root = seal_trace(ctx.trace)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return RunReport(
        run_id=f"lg_{mode}_linear_{scenario.scenario_id}_{uuid.uuid4().hex[:8]}",
        mode=mode,
        topology=TopologyType.LINEAR,
        scenario_id=scenario.scenario_id,
        scenario_title=scenario.title,
        backend=f"langgraph+{llm_adapter.backend_name}",
        fault=fault_spec,
        middleware=mw,
        metrics=metrics,
        final_output=final_output,
        ground_truth_summary=scenario.ground_truth_summary,
        messages=ctx.messages,
        verifications=ctx.verifications,
        trust_states=ctx.trust.snapshot(),
        quorum_records=ctx.quorum_records,
        trace=ctx.trace,
        provenance_graph=ctx.dag.to_dict(),
        topology_nodes=ctx.topo_nodes,
        topology_edges=ctx.topo_edges,
        duration_ms=elapsed_ms,
        audit_root_hash=audit_root,
        audit_verified=True,
    )
