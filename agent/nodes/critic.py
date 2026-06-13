"""Critic node: checks the analysis for grounding and drives the reflection loop."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agent.observability import observe_node
from agent.state import AgentState
from app.config import get_llm, get_settings


class CriticOutput(BaseModel):
    """Structured output of the critic."""

    critique: str = Field(
        ..., description="A critique of the analysis' factual grounding."
    )
    approved: bool = Field(
        ..., description="True if the analysis is well-grounded and complete."
    )
    reflection_needed: bool = Field(
        ...,
        description="True if the analyst should revise the analysis.",
    )


_SYSTEM_PROMPT = (
    "You are a meticulous research critic. Review the analyst's analysis for "
    "factual grounding against the provided arXiv search results. Flag any "
    "claims not supported by the sources. Approve the analysis only if it is "
    "well-grounded and complete. If it has fixable gaps, set reflection_needed "
    "so the analyst can revise it."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        (
            "human",
            "Analysis under review:\n{analysis}\n\n"
            "Search results (JSON):\n{search_results}",
        ),
    ]
)


def _summarize_results(results: list[dict]) -> str:
    trimmed = [
        {
            "arxiv_id": r.get("arxiv_id"),
            "title": r.get("title"),
            "summary": (r.get("summary") or "")[:600],
        }
        for r in results
    ]
    return json.dumps(trimmed, indent=2)


@observe_node("critic")
def critic_node(state: AgentState) -> dict:
    """Review the analysis, then either request reflection or finalize.

    Routing is driven by ``final_answer``: it is left ``None`` when another
    reflection pass is requested (and the loop budget allows it), which signals
    the graph to route back to the analyst; otherwise it is populated and the
    graph proceeds to ``END``.
    """

    settings = get_settings()
    analysis = state.get("analysis", "")
    results = state.get("search_results", [])
    reflection_count = state.get("reflection_count", 0)

    llm = get_llm()
    critic = _PROMPT | llm.with_structured_output(CriticOutput)
    result: CriticOutput = critic.invoke(
        {"analysis": analysis, "search_results": _summarize_results(results)}
    )

    can_reflect = reflection_count < settings.max_reflection_loops
    will_reflect = result.reflection_needed and not result.approved and can_reflect

    update: dict = {
        "critique": result.critique,
        "tool_calls_log": [
            {
                "node": "critic",
                "type": "llm",
                "provider_model": llm.__class__.__name__,
                "output": {
                    "approved": result.approved,
                    "reflection_needed": result.reflection_needed,
                    "reflection_count": reflection_count,
                    "will_reflect": will_reflect,
                },
            }
        ],
    }

    if will_reflect:
        # Loop back to the analyst for another pass.
        update["reflection_count"] = reflection_count + 1
        update["final_answer"] = None
    else:
        # Finalize: accept the analysis (or exhaust the reflection budget) and
        # compile citations.
        update["final_answer"] = analysis
        update["citations"] = state.get("citations", [])

    return update
