"""HTTP routes for the research agent service."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter()


class QueryRequest(BaseModel):
    """Incoming research query."""

    question: str = Field(..., description="The research question to investigate.")
    max_results: int = Field(
        default=5, ge=1, le=50, description="Maximum number of sources to retrieve."
    )


class QueryResponse(BaseModel):
    """Result of a research run."""

    question: str
    answer: str
    sources: list[str] = Field(default_factory=list)


class StatusResponse(BaseModel):
    """Service health/status payload."""

    status: str
    version: str


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Run the research agent against a question.

    This is a placeholder that wires up the request/response contract. The
    LangGraph graph defined in ``agent.graph`` will be invoked here.
    """

    # TODO: invoke the compiled LangGraph graph with the incoming question.
    return QueryResponse(
        question=request.question,
        answer="Not yet implemented.",
        sources=[],
    )


@router.get("/status", response_model=StatusResponse)
async def status() -> StatusResponse:
    """Return basic service status."""

    return StatusResponse(status="ok", version="0.1.0")
