"""Langfuse instrumentation helpers.

Everything here degrades gracefully to a no-op when Langfuse keys are not
configured (or the SDK/network is unavailable), so the agent runs identically
with or without observability enabled. Spans are grouped per-thread: the
``thread_id`` is used as both the trace id and the ``session_id`` so an entire
conversation (including resumed, human-in-the-loop runs) shows up as one session
in Langfuse.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from langchain_core.runnables import RunnableConfig

from app.config import get_settings

# Module-level cache for the Langfuse client. We use an explicit "initialized"
# flag so a ``None`` client (keys absent) is cached too and we don't retry init
# on every call.
_initialized = False
_client: Any = None


def get_langfuse() -> Any:
    """Return a cached Langfuse client, or ``None`` if it is not configured."""

    global _initialized, _client
    if _initialized:
        return _client

    _initialized = True
    settings = get_settings()

    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _client = None
        return None

    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
    except Exception:
        # Any import/auth/config error -> stay silent and run without tracing.
        _client = None

    return _client


def _thread_id_from_config(config: Optional[dict]) -> Optional[str]:
    """Best-effort extraction of the thread id from a LangGraph RunnableConfig."""

    if not config:
        return None
    try:
        return config.get("configurable", {}).get("thread_id")
    except Exception:
        return None


def _model_name() -> str:
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        return settings.anthropic_model
    return settings.openai_model


def _trim_results(results: list[dict]) -> list[dict]:
    """Compact arXiv results so spans don't carry full abstracts."""

    return [
        {"arxiv_id": r.get("arxiv_id"), "title": r.get("title")}
        for r in (results or [])
    ]


def _safe_input(state: dict) -> dict:
    return {
        "query": state.get("query"),
        "reflection_count": state.get("reflection_count", 0),
        "num_search_results": len(state.get("search_results") or []),
        "needs_human_review": state.get("needs_human_review"),
    }


def _safe_output(result: dict) -> dict:
    out = dict(result or {})
    if "search_results" in out:
        out["search_results"] = _trim_results(out["search_results"])
    return out


def _extract_usage(result: dict) -> Optional[dict]:
    """Pull token usage out of a node's tool_calls_log entries, if present."""

    for entry in (result or {}).get("tool_calls_log", []) or []:
        usage = entry.get("usage") or (entry.get("output") or {}).get("usage")
        if usage:
            return usage
    return None


def _get_trace(client: Any, thread_id: Optional[str]):
    """Create/reference the per-thread trace (idempotent on ``id``)."""

    if thread_id:
        return client.trace(id=thread_id, session_id=thread_id, name="research_graph")
    return client.trace(name="research_graph")


def observe_node(name: str) -> Callable:
    """Decorator that wraps a graph node in a Langfuse span.

    The wrapped node keeps its original ``node(state)`` body; the wrapper also
    accepts the LangGraph ``config`` (so it can recover the ``thread_id``),
    times execution, and records a span with inputs, outputs, model name and
    latency. All tracing is wrapped in try/except so it can never break a run.
    """

    def decorator(fn: Callable[[dict], dict]) -> Callable:
        def wrapper(state: dict, config: Optional[RunnableConfig] = None) -> dict:
            start = time.perf_counter()
            result = fn(state)
            latency_ms = (time.perf_counter() - start) * 1000.0

            client = get_langfuse()
            if client is not None:
                try:
                    metadata = {
                        "node": name,
                        "model": _model_name(),
                        "latency_ms": round(latency_ms, 2),
                    }
                    usage = _extract_usage(result)
                    if usage:
                        metadata["usage"] = usage

                    trace = _get_trace(client, _thread_id_from_config(config))
                    trace.span(
                        name=name,
                        input=_safe_input(state),
                        output=_safe_output(result),
                        metadata=metadata,
                    )
                except Exception:
                    pass

            return result

        # Do NOT use functools.wraps here: it would copy the original one-arg
        # signature and stop LangGraph from injecting ``config``.
        wrapper.__name__ = getattr(fn, "__name__", name)
        wrapper.__doc__ = fn.__doc__
        return wrapper

    return decorator


def log_run_completion(thread_id: Optional[str], state: dict) -> None:
    """Log the full tool_calls_log audit trail as a trace event and flush."""

    client = get_langfuse()
    if client is None:
        return

    try:
        trace = _get_trace(client, thread_id)
        trace.event(
            name="tool_calls_log",
            input={"tool_calls_log": state.get("tool_calls_log", [])},
            metadata={"event": "run_completion"},
        )
        trace.update(
            output={
                "final_answer": state.get("final_answer"),
                "citations": state.get("citations", []),
                "reflection_count": state.get("reflection_count", 0),
                "needs_human_review": state.get("needs_human_review", False),
            }
        )
        client.flush()
    except Exception:
        pass
