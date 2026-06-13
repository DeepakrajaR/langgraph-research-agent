"""Evaluation harness stub.

This module is a placeholder for offline evaluation of the research agent. The
intended flow is to run the compiled graph over a dataset of questions and score
the outputs (e.g. groundedness, relevance) — optionally logging traces and
scores to Langfuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EvalCase:
    """A single evaluation example."""

    question: str
    expected_keywords: list[str] = field(default_factory=list)


@dataclass
class EvalResult:
    """Outcome of evaluating one case."""

    question: str
    answer: str
    score: float


def run_eval(cases: list[EvalCase]) -> list[EvalResult]:
    """Run the agent over each case and score the result.

    Stub implementation: returns a zero-score result per case. Wire this up to
    ``agent.graph.compile_graph()`` and a real scoring function.
    """

    results: list[EvalResult] = []
    for case in cases:
        # TODO: invoke the compiled graph and score the answer.
        results.append(EvalResult(question=case.question, answer="", score=0.0))

    return results


if __name__ == "__main__":
    sample = [EvalCase(question="What are recent advances in retrieval-augmented generation?")]
    for result in run_eval(sample):
        print(result)
