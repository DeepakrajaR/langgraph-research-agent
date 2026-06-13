"""Shared state definition for the research agent graph."""

from __future__ import annotations

from typing import Annotated, TypedDict

from operator import add


class AgentState(TypedDict, total=False):
    """State threaded through the LangGraph nodes.

    Fields are accumulated across the planner -> retriever -> analyst -> critic
    pipeline. ``messages`` and ``sources`` use additive reducers so that nodes
    can append to them without clobbering prior values.
    """

    # The original research question.
    question: str

    # Plan produced by the planner node (list of sub-questions / steps).
    plan: list[str]

    # Raw documents/sources retrieved by the retriever node.
    sources: Annotated[list[dict], add]

    # Analyst's synthesized answer.
    analysis: str

    # Critic feedback on the current analysis.
    critique: str

    # Whether the critic accepted the analysis.
    approved: bool

    # Number of reflection loops executed so far.
    reflection_count: int

    # Free-form running log of messages across nodes.
    messages: Annotated[list[str], add]
