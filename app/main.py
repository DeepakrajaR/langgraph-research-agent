"""FastAPI application entry point.

Run with::

    uvicorn app.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent.observability import get_langfuse
from app.api.routes import router
from app.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: warm settings/Langfuse, flush on shutdown."""

    # Startup: cache settings and (optionally) the Langfuse client.
    app.state.settings = get_settings()
    get_langfuse()

    yield

    # Shutdown: flush any buffered Langfuse events.
    client = get_langfuse()
    if client is not None:
        try:
            client.flush()
            client.shutdown()
        except Exception:
            pass


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""

    app = FastAPI(
        title="LangGraph Research Agent",
        description=(
            "A LangGraph-based research agent with planner/retriever/analyst/"
            "critic nodes, human-in-the-loop interrupts, and Langfuse tracing."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
