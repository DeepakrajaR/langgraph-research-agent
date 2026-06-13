"""Analyst node: synthesizes arXiv results into a structured analysis."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agent.observability import observe_node
from agent.state import AgentState
from app.config import get_llm

# Below this confidence the analyst flags the run for human review.
_CONFIDENCE_THRESHOLD = 0.6


class AnalystOutput(BaseModel):
    """Structured output of the analyst."""

    analysis: str = Field(
        ..., description="A synthesized analysis grounded in the search results."
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence in the analysis, from 0.0 to 1.0.",
    )
    key_papers: list[str] = Field(
        default_factory=list,
        description="arXiv IDs of the papers most relevant to the analysis.",
    )


_SYSTEM_PROMPT = (
    "You are a research analyst. Synthesize the provided arXiv search results "
    "into a clear, well-structured analysis that answers the user's question. "
    "Ground every claim in the supplied papers and cite them by arXiv id. "
    "Report a calibrated confidence between 0 and 1, and list the arXiv ids of "
    "the key papers you relied on. If prior reviewer feedback is provided, "
    "address it directly."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        (
            "human",
            "Research question:\n{query}\n\n"
            "Search results (JSON):\n{search_results}\n\n"
            "Reviewer feedback (may be empty):\n{feedback}",
        ),
    ]
)


def _summarize_results(results: list[dict]) -> str:
    """Render search results compactly for the prompt (drop long abstracts)."""

    trimmed = [
        {
            "arxiv_id": r.get("arxiv_id"),
            "title": r.get("title"),
            "authors": r.get("authors", [])[:5],
            "summary": (r.get("summary") or "")[:600],
        }
        for r in results
    ]
    return json.dumps(trimmed, indent=2)


@observe_node("analyst")
def analyst_node(state: AgentState) -> dict:
    """Synthesize the retrieved sources into a structured analysis."""

    query = state.get("query", "")
    results = state.get("search_results", [])
    feedback = state.get("human_feedback") or state.get("critique") or ""

    llm = get_llm()
    analyst = _PROMPT | llm.with_structured_output(AnalystOutput)
    result: AnalystOutput = analyst.invoke(
        {
            "query": query,
            "search_results": _summarize_results(results),
            "feedback": feedback,
        }
    )

    needs_human_review = result.confidence < _CONFIDENCE_THRESHOLD

    log_entry = {
        "node": "analyst",
        "type": "llm",
        "provider_model": llm.__class__.__name__,
        "output": {
            "confidence": result.confidence,
            "key_papers": result.key_papers,
            "needs_human_review": needs_human_review,
        },
    }

    return {
        "analysis": result.analysis,
        "needs_human_review": needs_human_review,
        "tool_calls_log": [log_entry],
    }
