"""Streamlit front-end for the research agent.

Sends questions to the FastAPI ``/query`` endpoint and renders the result.
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="LangGraph Research Agent", page_icon="🔬")

st.title("🔬 LangGraph Research Agent")
st.caption("Ask a research question; the agent plans, retrieves from arXiv, analyzes, and critiques.")

question = st.text_area("Research question", placeholder="e.g. What are recent advances in RAG?")
max_results = st.slider("Max sources", min_value=1, max_value=50, value=5)

if st.button("Run research", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Researching..."):
            try:
                response = httpx.post(
                    f"{API_BASE_URL}/query",
                    json={"question": question, "max_results": max_results},
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
            else:
                st.subheader("Answer")
                st.write(data.get("answer", ""))

                sources = data.get("sources", [])
                if sources:
                    st.subheader("Sources")
                    for source in sources:
                        st.markdown(f"- {source}")
