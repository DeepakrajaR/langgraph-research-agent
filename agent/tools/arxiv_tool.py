"""arXiv search tool built on the ``arxiv`` Python SDK."""

from __future__ import annotations

import arxiv


def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv and return a list of normalized result dictionaries.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return.

    Returns:
        A list of dicts with ``title``, ``authors``, ``summary``, ``url``, and
        ``published`` keys. Returns an empty list for an empty query.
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
                "url": result.entry_id,
                "published": result.published.isoformat()
                if result.published
                else None,
            }
        )

    return results
