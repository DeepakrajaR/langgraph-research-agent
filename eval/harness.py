"""Evaluation harness for the research agent.

Drives the compiled graph end-to-end (auto-advancing through any
human-in-the-loop interrupts so evaluation is non-interactive) and scores the
result on a handful of lightweight metrics.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass

from agent.graph import research_graph
from app.config import get_settings

# Safety bound on how many times the harness will resume past an interrupt
# before giving up, so a misbehaving graph can't loop forever.
_MAX_AUTO_RESUMES = 10


@dataclass
class EvalResult:
    """Metrics for a single evaluated query."""

    query: str
    citation_count: int
    keyword_recall: float
    reflection_loops_used: int
    loop_runaway_detected: bool
    latency_ms: float
    final_answer: str | None = None


class EvalHarness:
    """Run queries through the agent and collect evaluation metrics."""

    def __init__(self) -> None:
        self.results: list[EvalResult] = []

    def _drive_to_completion(self, query: str, thread_id: str) -> dict:
        """Invoke the graph and auto-resume past any HITL interrupts."""

        config = {"configurable": {"thread_id": thread_id}}
        state = research_graph.invoke({"query": query}, config=config)

        resumes = 0
        while research_graph.get_state(config).next and resumes < _MAX_AUTO_RESUMES:
            research_graph.update_state(
                config, {"human_feedback": "(automated eval: proceed)"}
            )
            state = research_graph.invoke(None, config=config)
            resumes += 1

        return state

    @staticmethod
    def _keyword_recall(answer: str, expected_keywords: list[str]) -> float:
        """Fraction of expected keywords present in the answer (case-insensitive)."""

        if not expected_keywords:
            return 1.0
        haystack = (answer or "").lower()
        hits = sum(1 for kw in expected_keywords if kw.lower() in haystack)
        return hits / len(expected_keywords)

    def run_eval(self, query: str, expected_keywords: list[str]) -> EvalResult:
        """Run a single query and return its evaluation result."""

        settings = get_settings()
        thread_id = str(uuid.uuid4())

        start = time.perf_counter()
        state = self._drive_to_completion(query, thread_id)
        latency_ms = (time.perf_counter() - start) * 1000.0

        answer = state.get("final_answer")
        reflection_loops = state.get("reflection_count", 0)

        result = EvalResult(
            query=query,
            citation_count=len(state.get("citations", []) or []),
            keyword_recall=self._keyword_recall(answer or "", expected_keywords),
            reflection_loops_used=reflection_loops,
            loop_runaway_detected=reflection_loops >= settings.max_reflection_loops,
            latency_ms=round(latency_ms, 2),
            final_answer=answer,
        )

        self.results.append(result)
        return result

    def save_results(self, path: str) -> None:
        """Persist all collected results as JSON Lines."""

        with open(path, "w", encoding="utf-8") as fh:
            for result in self.results:
                fh.write(json.dumps(asdict(result)) + "\n")


if __name__ == "__main__":
    harness = EvalHarness()
    harness.run_eval(
        "What are recent advances in retrieval-augmented generation?",
        expected_keywords=["retrieval", "generation", "RAG"],
    )
    harness.save_results("eval_results.jsonl")
    for res in harness.results:
        print(res)
