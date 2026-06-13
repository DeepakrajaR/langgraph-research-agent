"""Basic smoke tests for the research agent graph."""

from __future__ import annotations

from agent.graph import build_graph, compile_graph
from agent.state import AgentState


def test_build_graph_returns_state_graph():
    """The graph builder should produce a graph with the expected nodes."""

    builder = build_graph()
    assert {"plan", "retrieve", "analyze", "critique"}.issubset(set(builder.nodes))


def test_compile_graph_is_runnable():
    """The compiled graph should expose an ``invoke`` method."""

    graph = compile_graph()
    assert hasattr(graph, "invoke")


def test_agent_state_is_typed_dict():
    """AgentState should behave as a TypedDict with the core fields."""

    state: AgentState = {"question": "test"}
    assert state["question"] == "test"
