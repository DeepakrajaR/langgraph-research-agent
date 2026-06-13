"""FastAPI application entry point."""

from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router
from app.config import get_settings


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""

    settings = get_settings()

    app = FastAPI(
        title="LangGraph Research Agent",
        description=(
            "A LangGraph-based research agent with planner/retriever/analyst/"
            "critic nodes."
        ),
        version="0.1.0",
    )

    # Expose settings on the app state for downstream handlers.
    app.state.settings = settings

    app.include_router(router)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
