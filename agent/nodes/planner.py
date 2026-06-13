"""Planner node: turns the research question into a structured plan."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from agent.observability import observe_node
from agent.state import AgentState
from app.config import get_llm


class PlannerOutput(BaseModel):
    """Structured output of the planner."""

    plan: str = Field(
        ...,
        description="A 3-5 step research plan, written as a numbered string.",
    )
    search_queries: list[str] = Field(
        ...,
        description="Concrete arXiv search queries derived from the plan.",
    )


_SYSTEM_PROMPT = (
    "You are a research planner. Given a user's research question, produce a "
    "concise research plan of 3 to 5 concrete steps, and a list of focused "
    "search queries suitable for searching arXiv. Keep queries short and "
    "keyword-oriented."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM_PROMPT),
        ("human", "Research question:\n{query}"),
    ]
)


@observe_node("planner")
def planner_node(state: AgentState) -> dict:
    """Generate a research plan and search queries from the user query."""

    query = state.get("query", "")

    llm = get_llm()
    planner = _PROMPT | llm.with_structured_output(PlannerOutput)
    result: PlannerOutput = planner.invoke({"query": query})

    log_entry = {
        "node": "planner",
        "type": "llm",
        "provider_model": llm.__class__.__name__,
        "input": {"query": query},
        "output": {
            "search_queries": result.search_queries,
            "num_steps": len(result.plan.splitlines()),
        },
    }

    return {
        "plan": result.plan,
        "search_queries": result.search_queries,
        "tool_calls_log": [log_entry],
    }
