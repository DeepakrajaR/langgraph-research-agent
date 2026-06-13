"""Retriever node: fetches and deduplicates arXiv results for the plan."""

from __future__ import annotations

from agent.observability import observe_node
from agent.state import AgentState
from agent.tools.arxiv_tool import arxiv_search

# Bounds enforced by the retriever regardless of how many queries the planner
# produced.
_MAX_QUERIES = 3
_RESULTS_PER_QUERY = 5


@observe_node("retriever")
def retriever_node(state: AgentState) -> dict:
    """Run each planned search query through the arXiv tool and merge results.

    Executes up to ``_MAX_QUERIES`` queries (``_RESULTS_PER_QUERY`` results
    each), deduplicates the combined results by ``arxiv_id``, and updates both
    ``search_results`` and ``citations``.
    """

    search_queries = state.get("search_queries") or []
    if not search_queries:
        # Fall back to the raw query if the planner produced no queries.
        search_queries = [state.get("query", "")]

    queries = [q for q in search_queries if q.strip()][:_MAX_QUERIES]

    seen_ids: set[str] = set()
    deduped: list[dict] = []
    log_entries: list[dict] = []

    for query in queries:
        results = arxiv_search.invoke(
            {"query": query, "max_results": _RESULTS_PER_QUERY}
        )
        log_entries.append(
            {
                "node": "retriever",
                "type": "tool",
                "tool": "arxiv_search",
                "input": {"query": query, "max_results": _RESULTS_PER_QUERY},
                "num_results": len(results),
            }
        )
        for item in results:
            arxiv_id = item.get("arxiv_id")
            if arxiv_id and arxiv_id in seen_ids:
                continue
            if arxiv_id:
                seen_ids.add(arxiv_id)
            deduped.append(item)

    citations = [
        f"{item['title']} ({item['arxiv_id']}) — {item['url']}"
        for item in deduped
    ]

    return {
        "search_results": deduped,
        "citations": citations,
        "tool_calls_log": log_entries,
    }
