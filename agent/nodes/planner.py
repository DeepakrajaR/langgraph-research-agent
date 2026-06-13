"""Planner node: turns the research question into a set of steps."""

from __future__ import annotations

from agent.state import AgentState


def planner_node(state: AgentState) -> dict:
    """Produce a simple plan for the incoming question.

    Placeholder implementation: emits a single-step plan. A real implementation
    would call the configured LLM to decompose the question into sub-questions.
    """

    question = state.get("question", "")
    plan = [f"Search arXiv for literature relevant to: {question}"]

    return {
        "plan": plan,
        "messages": [f"planner: produced {len(plan)} step(s)"],
    }
