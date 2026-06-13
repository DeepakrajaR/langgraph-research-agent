"""Streamlit front-end for the ML/AI Research Agent.

Talks to the FastAPI backend at ``API_BASE_URL`` and drives the
human-in-the-loop resume flow, keeping the active ``thread_id`` in
``st.session_state``.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")


# --------------------------------------------------------------------------- #
# Settings (read from .env via the app config, with a plain-env fallback)
# --------------------------------------------------------------------------- #
def load_settings() -> dict:
    """Read provider/HITL settings from the project config."""

    try:
        from app.config import get_settings

        s = get_settings()
        return {
            "llm_provider": s.llm_provider,
            "max_reflection_loops": s.max_reflection_loops,
            "hitl_enabled": s.hitl_enabled,
        }
    except Exception:
        return {
            "llm_provider": os.environ.get("LLM_PROVIDER", "openai"),
            "max_reflection_loops": int(os.environ.get("MAX_REFLECTION_LOOPS", "2")),
            "hitl_enabled": os.environ.get("HITL_ENABLED", "true").lower() == "true",
        }


# --------------------------------------------------------------------------- #
# Backend calls
# --------------------------------------------------------------------------- #
def post_query(query: str) -> dict:
    response = httpx.post(
        f"{API_BASE_URL}/query", json={"query": query}, timeout=180
    )
    response.raise_for_status()
    return response.json()


def post_resume(thread_id: str, feedback: str) -> dict:
    response = httpx.post(
        f"{API_BASE_URL}/query/{thread_id}/resume",
        json={"feedback": feedback},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_sidebar(settings: dict) -> None:
    with st.sidebar:
        st.header("Configuration")
        st.metric("LLM Provider", settings["llm_provider"])
        st.metric("Max Reflection Loops", settings["max_reflection_loops"])
        if settings["hitl_enabled"]:
            st.success("HITL: ON", icon="🧑‍⚖️")
        else:
            st.info("HITL: OFF", icon="🤖")


def render_results(result: dict) -> None:
    """Render the three result tabs for a completed run."""

    answer_tab, papers_tab, trace_tab = st.tabs(
        ["Answer", "Papers Found", "Agent Trace"]
    )

    with answer_tab:
        final_answer = result.get("final_answer")
        if final_answer:
            st.markdown(final_answer)
        else:
            st.info("No final answer was produced.")

    with papers_tab:
        papers = result.get("search_results") or []
        if papers:
            rows = [
                {
                    "Title": p.get("title", ""),
                    "Authors": ", ".join((p.get("authors") or [])[:4]),
                    "arXiv ID": p.get("arxiv_id", ""),
                    "Link": p.get("url", ""),
                }
                for p in papers
            ]
            st.dataframe(
                rows,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Link": st.column_config.LinkColumn("Link", display_text="Open")
                },
            )
        elif result.get("citations"):
            for citation in result["citations"]:
                st.markdown(f"- {citation}")
        else:
            st.info("No papers were retrieved.")

    with trace_tab:
        col1, col2 = st.columns(2)
        col1.metric("Reflection loops", result.get("reflection_loops", 0))
        if result.get("needed_human_review"):
            col2.warning("Needed human review", icon="⚠️")
        else:
            col2.success("No human review needed", icon="✅")

        with st.expander("tool_calls_log (JSON)", expanded=False):
            st.json(result.get("tool_calls_log") or [])


def render_human_review(result: dict) -> None:
    """Render the human-in-the-loop pause UI."""

    st.warning(
        "Agent paused for human review — analyst confidence was below threshold.",
        icon="⏸️",
    )
    feedback = st.text_area(
        "Your feedback for the analyst",
        key="feedback_input",
        placeholder="Add guidance, corrections, or additional context...",
    )
    if st.button("Resume Agent", type="primary"):
        with st.spinner("Resuming — analyzing and critiquing..."):
            try:
                result = post_resume(st.session_state.thread_id, feedback)
            except httpx.HTTPError as exc:
                st.error(f"Resume failed: {exc}")
                return
        st.session_state.result = result
        st.rerun()


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="ML/AI Research Agent", page_icon="🔬")

    settings = load_settings()
    render_sidebar(settings)

    st.title("🔬 ML/AI Research Agent")
    st.caption("Powered by LangGraph + arXiv")

    st.session_state.setdefault("thread_id", None)
    st.session_state.setdefault("result", None)

    query = st.text_input(
        "Research question",
        placeholder="Enter your research question about ML/AI...",
        label_visibility="collapsed",
    )

    if st.button("Research", type="primary"):
        if not query.strip():
            st.warning("Please enter a research question.")
        else:
            with st.spinner("Researching — planning, retrieving papers, analyzing, critic reviewing..."):
                try:
                    result = post_query(query)
                except httpx.HTTPError as exc:
                    st.error(f"Request failed: {exc}")
                    result = None
            if result is not None:
                st.session_state.thread_id = result.get("thread_id")
                st.session_state.result = result

    result = st.session_state.result
    if result is None:
        return

    if result.get("status") == "awaiting_human":
        render_human_review(result)
    else:
        render_results(result)


# Streamlit re-executes this module top-to-bottom on every interaction.
main()
