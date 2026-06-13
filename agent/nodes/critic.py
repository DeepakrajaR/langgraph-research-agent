"""Critic node: evaluates the analyst's output and may trigger a reflection loop."""

from __future__ import annotations

from agent.state import AgentState


def critic_node(state: AgentState) -> dict:
    """Critique the current analysis.

    Placeholder implementation: approves any non-empty analysis and increments
    the reflection counter. A real implementation would prompt the configured
    LLM to judge completeness and grounding, returning ``approved=False`` to
    request another retrieval/analysis pass.
    """

    analysis = state.get("analysis", "")
    reflection_count = state.get("reflection_count", 0)

    approved = bool(analysis.strip())
    critique = "Analysis is non-empty." if approved else "Analysis is empty."

    return {
        "approved": approved,
        "critique": critique,
        "reflection_count": reflection_count + 1,
        "messages": [f"critic: approved={approved}"],
    }
