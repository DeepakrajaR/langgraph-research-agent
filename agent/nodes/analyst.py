"""Analyst node: synthesizes retrieved sources into an answer."""

from __future__ import annotations

from agent.state import AgentState


def analyst_node(state: AgentState) -> dict:
    """Synthesize an analysis from the retrieved sources.

    Placeholder implementation: summarizes how many sources were available. A
    real implementation would prompt the configured LLM with the sources.
    """

    sources = state.get("sources", [])
    question = state.get("question", "")

    analysis = (
        f"Based on {len(sources)} retrieved source(s), here is a preliminary "
        f"analysis of: {question}"
    )

    return {
        "analysis": analysis,
        "messages": [f"analyst: synthesized analysis from {len(sources)} source(s)"],
    }
