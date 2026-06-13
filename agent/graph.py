"""LangGraph ``StateGraph`` wiring for the research agent.

The graph implements a plan -> retrieve -> analyze -> critique pipeline with a
reflection loop: if the critic does not approve the analysis (and we are under
``MAX_REFLECTION_LOOPS``), control returns to the retriever for another pass.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from agent.nodes.analyst import analyst_node
from agent.nodes.critic import critic_node
from agent.nodes.planner import planner_node
from agent.nodes.retriever import retriever_node
from agent.state import AgentState
from app.config import get_settings


def _should_continue(state: AgentState) -> str:
    """Decide whether to loop back for another reflection pass or finish."""

    settings = get_settings()

    if state.get("approved"):
        return "end"

    if state.get("reflection_count", 0) >= settings.max_reflection_loops:
        return "end"

    return "retrieve"


def build_graph() -> StateGraph:
    """Construct the (uncompiled) research agent ``StateGraph``."""

    builder = StateGraph(AgentState)

    builder.add_node("plan", planner_node)
    builder.add_node("retrieve", retriever_node)
    builder.add_node("analyze", analyst_node)
    builder.add_node("critique", critic_node)

    builder.set_entry_point("plan")
    builder.add_edge("plan", "retrieve")
    builder.add_edge("retrieve", "analyze")
    builder.add_edge("analyze", "critique")
    builder.add_conditional_edges(
        "critique",
        _should_continue,
        {"retrieve": "retrieve", "end": END},
    )

    return builder


def compile_graph():
    """Build and compile the graph into a runnable."""

    return build_graph().compile()
