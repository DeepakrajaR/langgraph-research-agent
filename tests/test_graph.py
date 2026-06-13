"""Tests for the research agent graph, tools, nodes, and eval harness.

External dependencies (the LLM and the arXiv SDK) are mocked so the suite is
deterministic, offline, and requires no API keys.
"""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

import agent.tools.arxiv_tool as arxiv_tool
from agent.graph import build_graph
from agent.nodes.analyst import AnalystOutput
from agent.nodes.critic import CriticOutput
from agent.nodes.planner import PlannerOutput, planner_node
from agent.tools.arxiv_tool import arxiv_search
from eval.harness import EvalHarness


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class _FakeAuthor:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeResult:
    """Stand-in for an ``arxiv.Result``."""

    def __init__(self, idx: int) -> None:
        self.title = f"Paper {idx} on attention"
        self.authors = [_FakeAuthor("A. Researcher")]
        self.summary = "A study of transformer attention and LoRA fine-tuning."
        self._sid = f"2106.0968{idx}v1"
        self.entry_id = f"http://arxiv.org/abs/{self._sid}"

    def get_short_id(self) -> str:
        return self._sid


class _FakeArxivClient:
    def results(self, search):  # noqa: ANN001 - mirrors arxiv.Client API
        return iter([_FakeResult(1), _FakeResult(2)])


def _fake_llm(canned_by_schema: dict):
    """Build a fake chat model whose structured output returns canned objects."""

    class _FakeLLM:
        def with_structured_output(self, schema, **_kwargs):
            value = canned_by_schema[schema]
            return RunnableLambda(lambda _prompt_value: value)

    return _FakeLLM()


_CANNED = {
    PlannerOutput: PlannerOutput(
        plan="1. Search arXiv\n2. Read abstracts\n3. Synthesize findings",
        search_queries=["LoRA fine-tuning", "low-rank adaptation"],
    ),
    AnalystOutput: AnalystOutput(
        analysis="LoRA is a parameter-efficient fine-tuning method using low-rank "
        "adapters injected into attention layers.",
        confidence=0.9,
        key_papers=["2106.09681v1"],
    ),
    CriticOutput: CriticOutput(
        critique="Claims are grounded in the retrieved papers.",
        approved=True,
        reflection_needed=False,
    ),
}


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_arxiv_tool_returns_results(monkeypatch):
    """arxiv_search returns >= 1 normalized result with the expected keys."""

    monkeypatch.setattr(arxiv_tool.arxiv, "Client", lambda: _FakeArxivClient())

    results = arxiv_search.invoke(
        {"query": "transformer attention mechanism", "max_results": 5}
    )

    assert len(results) >= 1
    expected_keys = {"title", "authors", "summary", "arxiv_id", "url"}
    assert expected_keys.issubset(results[0].keys())


def test_planner_node_output_schema(monkeypatch):
    """With a mocked LLM, the planner emits a valid PlannerOutput-shaped result."""

    monkeypatch.setattr(
        "agent.nodes.planner.get_llm", lambda *a, **k: _fake_llm(_CANNED)
    )

    result = planner_node({"query": "What is LoRA fine-tuning?"})

    assert isinstance(result["plan"], str) and result["plan"]
    assert isinstance(result["search_queries"], list) and result["search_queries"]

    # The schema validates a well-formed payload and rejects a malformed one.
    assert PlannerOutput(plan="x", search_queries=["a"]).search_queries == ["a"]
    with pytest.raises(ValidationError):
        PlannerOutput(plan="x")  # missing required search_queries


def test_full_graph_smoke(monkeypatch):
    """End-to-end run with HITL disabled produces an answer and citations."""

    from langgraph.checkpoint.memory import MemorySaver

    # HITL off -> no interrupt before the analyst; the graph runs to completion.
    monkeypatch.setenv("HITL_ENABLED", "false")

    # Mock the LLM in every node and the arXiv SDK so the run is offline.
    for module in ("planner", "analyst", "critic"):
        monkeypatch.setattr(
            f"agent.nodes.{module}.get_llm", lambda *a, **k: _fake_llm(_CANNED)
        )
    monkeypatch.setattr(arxiv_tool.arxiv, "Client", lambda: _FakeArxivClient())

    graph = build_graph().compile(checkpointer=MemorySaver())
    state = graph.invoke(
        {"query": "What is LoRA fine-tuning?"},
        config={"configurable": {"thread_id": "smoke-test"}},
    )

    assert state.get("final_answer") is not None
    assert state.get("citations")


def test_eval_harness(monkeypatch):
    """EvalHarness computes a non-zero keyword recall on a canned result."""

    harness = EvalHarness()
    monkeypatch.setattr(
        harness,
        "_drive_to_completion",
        lambda query, thread_id: {
            "final_answer": "Retrieval-augmented generation improves grounding.",
            "citations": ["Paper A (1234.5678v1) — http://arxiv.org/abs/1234.5678v1"],
            "reflection_count": 1,
        },
    )

    result = harness.run_eval("What is RAG?", ["retrieval", "generation"])

    assert result.keyword_recall > 0
    assert result.citation_count == 1
    assert result.reflection_loops_used == 1
