"""HTTP routes for the research agent service."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from agent.graph import research_graph
from agent.observability import log_run_completion

router = APIRouter()


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class QueryRequest(BaseModel):
    """Incoming research query."""

    query: str = Field(..., description="The research question to investigate.")
    thread_id: str | None = Field(
        default=None,
        description="Optional thread id; generated if omitted.",
    )


class HumanFeedbackRequest(BaseModel):
    """Feedback injected to resume an interrupted run."""

    feedback: str = Field(..., description="Human feedback for the analyst.")


class QueryResponse(BaseModel):
    """Result of a research run (or its current paused state)."""

    thread_id: str
    final_answer: str | None
    citations: list[str]
    reflection_loops: int
    needed_human_review: bool
    status: str
    # Surfaced for the UI's "Papers Found" and "Agent Trace" tabs.
    search_results: list[dict] = Field(default_factory=list)
    tool_calls_log: list[dict] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _is_interrupted(thread_id: str) -> bool:
    """True if the graph paused with pending work (a HITL interrupt)."""

    snapshot = research_graph.get_state(_config(thread_id))
    return bool(snapshot.next)


def _build_response(thread_id: str, state: dict, interrupted: bool) -> QueryResponse:
    return QueryResponse(
        thread_id=thread_id,
        final_answer=state.get("final_answer"),
        citations=state.get("citations", []) or [],
        reflection_loops=state.get("reflection_count", 0),
        needed_human_review=bool(state.get("needs_human_review", False)),
        status="awaiting_human" if interrupted else "completed",
        search_results=state.get("search_results", []) or [],
        tool_calls_log=state.get("tool_calls_log", []) or [],
    )


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Start a research run.

    Invokes the LangGraph agent under a generated (or provided) ``thread_id``.
    If the graph pauses at a human-in-the-loop interrupt, the response carries
    ``status="awaiting_human"`` and the run can be continued via the resume
    endpoint.
    """

    thread_id = request.thread_id or str(uuid.uuid4())

    state = research_graph.invoke({"query": request.query}, config=_config(thread_id))

    interrupted = _is_interrupted(thread_id)
    if not interrupted:
        log_run_completion(thread_id, state)

    return _build_response(thread_id, state, interrupted)


@router.post("/query/{thread_id}/resume", response_model=QueryResponse)
async def resume(thread_id: str, request: HumanFeedbackRequest) -> QueryResponse:
    """Resume an interrupted run with human feedback injected into state."""

    snapshot = research_graph.get_state(_config(thread_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown thread_id.")
    if not snapshot.next:
        raise HTTPException(status_code=409, detail="Run is not awaiting human input.")

    # Inject the feedback into the checkpointed state, then continue the run by
    # invoking with no new input.
    research_graph.update_state(
        _config(thread_id), {"human_feedback": request.feedback}
    )
    state = research_graph.invoke(None, config=_config(thread_id))

    interrupted = _is_interrupted(thread_id)
    if not interrupted:
        log_run_completion(thread_id, state)

    return _build_response(thread_id, state, interrupted)


@router.get("/health")
async def health() -> dict:
    """Liveness probe."""

    return {"status": "ok"}
