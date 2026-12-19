# LaneSure Claims Desk · LangChain & LangGraph Enterprise Edition

**Built at FDE Academy Hackathon RAGnarök** · FDE Academy Founding Summit, Goa · 18 to 19 December 2026 · Hiring partner: Algoleap

An enterprise-grade, multimodal **Claims Desk AI + Voice AI** assistant orchestrated with **LangGraph (`StateGraph` + `MemorySaver`)**, **LangChain (`BaseRetriever`, `StructuredTool`, `ChatOpenAI.with_fallbacks()`)**, and **LangSmith observability**—while preserving **100% deterministic Python financial math**, pre-retrieval RBAC, PII masking, and **110/110** verified RAGnarök scenario accuracy.

| | |
|---|---|
| Companion Pure-Python Live App | [https://fde-academy-hackathon-ragnarok.onrender.com/](https://fde-academy-hackathon-ragnarok.onrender.com/) |
| Team (Solo) | Kancharla Vamsikrishna Prasad — [github.com/vamsilearner](https://github.com/vamsilearner) |
| Deploy Ready | Includes `Dockerfile`, `render.yaml` (Render Blueprint), `docker-compose.yml`, and GitHub Actions CI |

## Why Two Editions?

| Dimension | Pure-Python Edition (v1) | LangChain + LangGraph Edition (v2 — This Repo) |
|---|---|---|
| **Orchestration** | Direct FastAPI + Python router | **LangGraph `StateGraph`** with conditional edges & `MemorySaver` checkpointer |
| **Retrieval Interface** | Pure-Python Hybrid BM25 + TF-IDF + RRF | **LangChain `BaseRetriever`** (`app/lc_retriever.py`) returning typed `Document` spans |
| **Deterministic Math** | Direct Python `claims_engine.py` | **LangChain `StructuredTool`** (`app/lc_tools.py`) with Pydantic v2 schemas (zero LLM math drift) |
| **LLM Failover** | Custom `httpx` router | **`ChatOpenAI.with_fallbacks()`** (`app/lc_llm.py`) across OpenRouter → Groq |
| **Observability** | Structured JSON logs | **LangSmith Tracing** (`LANGCHAIN_TRACING_V2=true`) + live `GET /graph/mermaid` topology |
| **Verified Accuracy** | **110 / 110** (44/44 scenarios) | **110 / 110** (44/44 scenarios) + graph node trace per request |

## LangGraph StateGraph Architecture

```mermaid
flowchart TD
    START(["START · POST /ask"]) --> GUARD["security_guard<br/>RBAC · Auth Letters · Injection Sanitizer"]
    GUARD -->|blocked| FINAL["finalize<br/>PII Scrubber · Citation Verifier · Trace"]
    GUARD -->|allowed| ROUTE["route_intent<br/>MemorySaver Checkpointer · Intent Classifier"]
    ROUTE -->|deterministic| MATH["deterministic_claims<br/>Read-Only SQLite + LangChain StructuredTools"]
    ROUTE -->|rag| RAG["hybrid_rag<br/>LangChain BaseRetriever + ChatOpenAI Fallbacks"]
    MATH --> FINAL
    RAG --> FINAL
    FINAL --> END(["END · JSON + Voice TTS"])
```

Live graph topology is also exposed directly from the running service at **`GET /graph/mermaid`**.

## Key Enterprise Modules

- **`app/graph.py`** — Compiled 5-node LangGraph `StateGraph` (`security_guard` → `route_intent` → `deterministic_claims` / `hybrid_rag` → `finalize`) with `MemorySaver` thread checkpointing (`conversation_id`).
- **`app/lc_retriever.py`** — `LaneSureHybridRetriever(BaseRetriever)` wrapping Hybrid BM25 + TF-IDF Cosine + RRF + Cross-Ref with clause-level metadata.
- **`app/lc_tools.py`** — Pydantic v2 `StructuredTool` wrappers (`lookup_claim_bundle`, `check_policy_wording_version`, `search_claims_corpus`).
- **`app/lc_llm.py`** — `LangChainLLMRouter` chaining OpenRouter (`Llama 3.3 70B`, `Gemma 4 31B`, `Qwen 3 32B`) → Groq (`gpt-oss-120b`, `gpt-oss-20b`) via `.with_fallbacks()`.
- **`app/static/index.html`** — Voice AI UI (continuous dictation with 2.5 s silence grace period, Stop Speaking TTS, Show/Hide References toggle, Hinglish + Groq Whisper STT).

## Run Locally

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
cp app/.env.example app/.env                     # add OPENROUTER_API_KEY (optional: GROQ_API_KEY, LANGCHAIN_API_KEY)
python app/app.py                                # serves http://127.0.0.1:8000 (UI + /ask + /docs + /graph/mermaid)
```

Or via Docker Compose:

```bash
docker compose up --build
```

## One-Click Deploy on Render

1. Push this folder to a new GitHub repository (e.g., `lanesure-claims-langgraph`).
2. In **Render Dashboard → New → Blueprint**, connect that repository — `render.yaml` configures Docker build, `/health` checks, and environment variables automatically.
3. Set `OPENROUTER_API_KEY` (and optionally `GROQ_API_KEY`, `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY`) and click **Apply**.

## Evaluation & Verification

```bash
python tools/runner.py --url http://127.0.0.1:8000/ask --questions scenarios/questions.jsonl --out answers.jsonl
python tools/score.py --scorecard SCORECARD.md
python eval/retrieval_eval.py
```

*LaneSure General Insurance is a fictional company. Every name, number and record in this repository is synthetic.*