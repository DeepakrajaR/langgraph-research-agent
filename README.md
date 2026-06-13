# 🔬 ML/AI Research Agent

A LangGraph-based research agent that plans, retrieves from arXiv, analyzes, and self-critiques its findings — with a human-in-the-loop gate, reflection loop, FastAPI service, Streamlit UI, and Langfuse observability.

![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-1C3C3C?logo=langchain&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![arXiv](https://img.shields.io/badge/arXiv-API-B31B1B?logo=arxiv&logoColor=white)
![Langfuse](https://img.shields.io/badge/Langfuse-observability-2E1065)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)

## Architecture

```
                 ┌───────────────┐        ┌───────────────┐
   User  ───────▶│   Streamlit   │ ─────▶ │    FastAPI    │
                 │      UI       │ ◀───── │   /query      │
                 └───────────────┘        └───────┬───────┘
                                                  │ invoke / resume
                                                  ▼
                 ┌─────────────────────────────────────────────────┐
                 │                  LangGraph                        │
                 │                                                   │
                 │   ┌─────────┐   ┌───────────┐   ┌──────────┐      │
                 │   │ Planner │ ─▶│ Retriever │ ─▶│ Analyst  │      │
                 │   └─────────┘   └─────┬─────┘   └────┬─────┘      │
                 │                       │              │            │
                 │                       │              ▼            │
                 │                       │         ┌──────────┐      │
                 │                       │         │  Critic  │      │
                 │                       │         └────┬─────┘      │
                 │                       │              │            │
                 │      reflection loop  └◀─────────────┘            │
                 │      (Critic → Analyst, bounded by                │
                 │       MAX_REFLECTION_LOOPS)                       │
                 └───────────────────────┬───────────────────────────┘
                                         │ arxiv_search tool
                                         ▼
                                  ┌───────────────┐
                                  │   arXiv API   │
                                  └───────────────┘

   ⏸  HITL gate: interrupt_before the Analyst when HITL_ENABLED=true.
   📊 Langfuse: every node emits a span; the tool_calls_log is logged on completion.
```

## Why this architecture

- **Pydantic contracts everywhere.** Every node's LLM output (`PlannerOutput`, `AnalystOutput`, `CriticOutput`) and every API payload is a Pydantic model. This turns "the model returned something weird" into a validation error at the boundary instead of a silent downstream bug, and gives the structured-output calls a schema to retry against.
- **Human-in-the-loop gate.** The graph compiles with `interrupt_before=["analyst"]` (when `HITL_ENABLED=true`), so a person can inspect the plan and retrieved papers — and inject feedback via `/query/{thread_id}/resume` — before expensive synthesis runs. The analyst also flags low-confidence runs so reviewers know when their attention matters.
- **Reflection loop.** The critic checks the analysis for factual grounding against the retrieved sources and can route back to the analyst for another pass. The loop is bounded by `MAX_REFLECTION_LOOPS` so reflection improves quality without running away.
- **Langfuse observability.** Each node is wrapped in a trace span (inputs, outputs, model, latency) and the full `tool_calls_log` audit trail is logged on completion, with `session_id = thread_id` for conversation-level tracing. It degrades to a no-op when keys are absent, so it never blocks local runs.

## Quickstart

```bash
# 1. Clone
git clone git@github.com:DeepakrajaR/langgraph-research-agent.git
cd langgraph-research-agent

# 2. Configure environment
cp .env.example .env        # then fill in your API keys

# 3. Install (editable)
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 4. Run the API
uvicorn app.main:app --reload

# 5. Run the UI (in a second terminal)
streamlit run ui/streamlit_app.py
```

The API serves at `http://localhost:8000` (docs at `/docs`); the UI talks to it at that address.

## Environment variables

| Variable | Description | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | Which provider to use: `openai` or `anthropic` | `openai` |
| `OPENAI_API_KEY` | OpenAI API key (when provider is `openai`) | — |
| `OPENAI_MODEL` | OpenAI model name | `gpt-4o` |
| `ANTHROPIC_API_KEY` | Anthropic API key (when provider is `anthropic`) | — |
| `ANTHROPIC_MODEL` | Anthropic model name | `claude-sonnet-4-6` |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key (tracing is off if unset) | — |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key (tracing is off if unset) | — |
| `LANGFUSE_HOST` | Langfuse host | `https://cloud.langfuse.com` |
| `HITL_ENABLED` | Enable the human-in-the-loop interrupt | `true` |
| `MAX_REFLECTION_LOOPS` | Max critic→analyst reflection passes | `2` |

## Eval harness

```python
from eval.harness import EvalHarness

harness = EvalHarness()
harness.run_eval(
    "What are recent advances in retrieval-augmented generation?",
    expected_keywords=["retrieval", "generation", "RAG"],
)
harness.save_results("eval_results.jsonl")
```

Each `EvalResult` records `citation_count`, `keyword_recall`, `reflection_loops_used`,
`loop_runaway_detected`, and `latency_ms`. Results are saved as JSON Lines.

## Tests

```bash
pytest tests/ -v
```

The suite mocks the LLM and the arXiv SDK, so it runs offline and needs no API keys.

## Project layout

```
app/      FastAPI service (/query, /query/{id}/resume, /health), config, LLM factory
agent/    LangGraph StateGraph, nodes (planner/retriever/analyst/critic), arXiv tool, Langfuse
eval/     evaluation harness
ui/       Streamlit front-end
tests/    pytest suite
```
