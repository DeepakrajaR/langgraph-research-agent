"""LangChain-compatible arXiv search tool built on the ``arxiv`` Python SDK."""

from __future__ import annotations

import arxiv
from langchain_core.tools import tool
from pydantic import BaseModel, Field


class ArxivSearchInput(BaseModel):
    """Input schema for the arXiv search tool."""

    query: str = Field(..., description="The search query to send to arXiv.")
    max_results: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of results to return.",
    )


@tool(args_schema=ArxivSearchInput)
def arxiv_search(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv for papers matching a query.

    Queries the arXiv API and returns the most relevant papers. Use this tool to
    find scientific literature (titles, authors, and abstracts) relevant to a
    research question.

    Args:
        query: The search query string (keywords, author names, or phrases).
        max_results: Maximum number of results to return (1-50, default 5).

    Returns:
        A list of dictionaries, one per paper, each with the keys:
            - ``title``: The paper title.
            - ``authors``: A list of author names.
            - ``summary``: The abstract.
            - ``arxiv_id``: The short arXiv identifier (e.g. ``2301.12345v1``).
            - ``url``: A link to the arXiv abstract page.
        Returns an empty list for a blank query.
    """

    if not query.strip():
        return []

    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    results: list[dict] = []
    for result in client.results(search):
        results.append(
            {
                "title": result.title,
                "authors": [author.name for author in result.authors],
                "summary": result.summary,
                "arxiv_id": result.get_short_id(),
                "url": result.entry_id,
            }
        )

    return results
