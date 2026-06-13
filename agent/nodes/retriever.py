"""Retriever node: gathers sources for the planned steps."""

from __future__ import annotations

from agent.state import AgentState
from agent.tools.arxiv_tool import search_arxiv


def retriever_node(state: AgentState) -> dict:
    """Retrieve sources from arXiv for the research question.

    Placeholder implementation: runs a single arXiv search on the question.
    """

    question = state.get("question", "")
    results = search_arxiv(question, max_results=5)

    return {
        "sources": results,
        "messages": [f"retriever: fetched {len(results)} source(s)"],
    }
