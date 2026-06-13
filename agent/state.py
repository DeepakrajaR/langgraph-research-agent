"""Shared state definition for the research agent graph."""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    """State threaded through the LangGraph nodes.

    The state is accumulated across the planner -> retriever -> analyst ->
    critic pipeline (with an analyst<-critic reflection loop). ``tool_calls_log``
    uses an additive reducer so that every node can append audit entries without
    clobbering the entries written by earlier nodes.
    """

    # The user's research question.
    query: str

    # Research plan produced by the planner node.
    plan: str

    # Search queries derived by the planner; consumed by the retriever.
    search_queries: list[str]

    # Raw arXiv results gathered by the retriever node.
    search_results: list[dict]

    # Analyst's synthesized analysis.
    analysis: str

    # Critic's review of the analysis.
    critique: str

    # Number of reflection loops executed so far.
    reflection_count: int

    # Set by the analyst when confidence is low; gates human-in-the-loop review.
    needs_human_review: bool

    # Optional feedback injected by a human during an interrupt.
    human_feedback: str | None

    # Final answer, populated by the critic once the analysis is accepted.
    final_answer: str | None

    # Citations compiled for the final answer.
    citations: list[str]

    # Append-only audit trail of tool/LLM calls made across all nodes.
    tool_calls_log: Annotated[list[dict], add]
