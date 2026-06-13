"""LangGraph ``StateGraph`` wiring for the research agent.

Pipeline: ``planner -> retriever -> analyst -> critic``. The critic drives a
reflection loop back to the analyst (bounded by ``MAX_REFLECTION_LOOPS``) and
otherwise proceeds to ``END``.

Human-in-the-loop: when ``HITL_ENABLED`` is set, the graph is compiled with
``interrupt_before=["analyst"]`` so execution pauses before the analyst runs.
Callers can inspect ``state["needs_human_review"]`` (set by a prior low-confidence
analyst pass), optionally write ``human_feedback`` into the state, and resume.

Persistence: a SQLite checkpointer (``SqliteSaver``) backs the graph at
``./checkpoints/agent.db`` so interrupted runs can be resumed by thread id.
"""

from __future__ import annotations

import os
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from agent.nodes.analyst import analyst_node
from agent.nodes.critic import critic_node
from agent.nodes.planner import planner_node
from agent.nodes.retriever import retriever_node
from agent.observability import get_langfuse
from agent.state import AgentState
from app.config import get_settings

CHECKPOINT_DIR = "./checkpoints"
CHECKPOINT_DB = os.path.join(CHECKPOINT_DIR, "agent.db")


def route_after_critic(state: AgentState) -> str:
    """Route back to the analyst for reflection, or finish.

    The critic leaves ``final_answer`` as ``None`` when it wants another
    reflection pass; any populated ``final_answer`` means the run is done.
    """

    if state.get("final_answer") is None:
        return "analyst"
    return END


def build_graph() -> StateGraph:
    """Construct the (uncompiled) research agent ``StateGraph``."""

    builder = StateGraph(AgentState)

    builder.add_node("planner", planner_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("critic", critic_node)

    builder.set_entry_point("planner")
    builder.add_edge("planner", "retriever")
    builder.add_edge("retriever", "analyst")
    builder.add_edge("analyst", "critic")
    builder.add_conditional_edges(
        "critic",
        route_after_critic,
        {"analyst": "analyst", END: END},
    )

    return builder


def _make_checkpointer() -> SqliteSaver:
    """Create a persistent SQLite checkpointer at ``CHECKPOINT_DB``."""

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
    return SqliteSaver(conn)


def compile_graph():
    """Build and compile the research graph with checkpointing and HITL."""

    settings = get_settings()

    # Warm the Langfuse client (no-op if keys are unset). Node spans and the
    # completion event reuse this same cached client.
    get_langfuse()

    builder = build_graph()

    interrupt_before = ["analyst"] if settings.hitl_enabled else []

    return builder.compile(
        checkpointer=_make_checkpointer(),
        interrupt_before=interrupt_before,
    )


# Compiled, runnable graph exported for the API/UI to invoke.
research_graph = compile_graph()
