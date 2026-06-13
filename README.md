# langgraph-research-agent

> Placeholder — a LangGraph-based research agent.

A research agent built on [LangGraph](https://github.com/langchain-ai/langgraph) that
plans, retrieves (via arXiv), analyzes, and critiques its own output through a
reflection loop. Exposed over a FastAPI service with a Streamlit UI, and instrumented
with Langfuse.

## Structure

- `app/` — FastAPI service (`/query`, `/status`) and configuration.
- `agent/` — LangGraph `StateGraph`, nodes (planner, retriever, analyst, critic), and tools.
- `eval/` — evaluation harness.
- `ui/` — Streamlit front-end.
- `tests/` — smoke tests.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Run the UI:

```bash
streamlit run ui/streamlit_app.py
```
