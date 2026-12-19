"""LaneSure Enterprise AI + Voice AI Claims Desk — LangChain & LangGraph Edition (FastAPI)."""
from __future__ import annotations

import os
import sys
import time
from typing import Any, Optional

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

# Ensure app/ modules resolve regardless of working directory
APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from claims_engine import ClaimsDB
from config import DATA_DIR, SCENARIO_DATE
from graph import ClaimsWorkflowGraph, LANGGRAPH_AVAILABLE
from ingest import ingest_corpus
from lc_llm import LANGCHAIN_OPENAI_AVAILABLE, lc_llm_router
from llm import llm_router
from retrieval import HybridRetriever

t0 = time.time()
DB = ClaimsDB(DATA_DIR)
CORPUS = ingest_corpus(DATA_DIR)
RETRIEVER = HybridRetriever(CORPUS.chunks)
WORKFLOW = ClaimsWorkflowGraph(DB, CORPUS, RETRIEVER)
BOOT_MS = int((time.time() - t0) * 1000)

app = FastAPI(
    title="LaneSure Claims Desk · LangChain & LangGraph Enterprise Edition",
    description=(
        "Enterprise Multimodal Claims AI + Voice AI orchestrated with LangGraph StateGraph, "
        "LangChain BaseRetriever & StructuredTools, OpenRouter/Groq fallbacks, RBAC, and PII masking."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class User(BaseModel):
    id: str
    role: str


class AskRequest(BaseModel):
    question: str
    user: User
    conversation_id: Optional[str] = None


@app.get("/")
def serve_ui():
    index_path = os.path.join(APP_DIR, "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "service": "LaneSure Claims Desk AI (LangChain + LangGraph Edition)",
        "docs": "/docs",
        "graph": "/graph/mermaid",
        "endpoint": "POST /ask",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "edition": "langchain-langgraph-enterprise",
        "langgraph_active": LANGGRAPH_AVAILABLE,
        "langchain_openai_active": LANGCHAIN_OPENAI_AVAILABLE,
        "registered_tools": [t.name for t in WORKFLOW.tools],
        "scenario_date": SCENARIO_DATE.isoformat(),
        "boot_ms": BOOT_MS,
        "chunks_indexed": len(CORPUS.chunks),
        "file_stats": CORPUS.file_stats,
        "llm_configured": llm_router.has_configured_provider() or bool(lc_llm_router.configured_models),
        "langsmith_tracing": os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true",
    }


@app.get("/graph/mermaid", response_class=PlainTextResponse)
def graph_mermaid() -> str:
    """Return the live LangGraph StateGraph topology in Mermaid format."""
    return WORKFLOW.get_mermaid_diagram()


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    q = (req.question or "").strip()
    if not q:
        return {
            "answer": "Please enter or speak a question (for example, a claim number like CL-26-0004802 or a policy rule).",
            "value": None,
            "citations": [],
            "graph_trace": ["input_validation"],
            "latency_ms": 0,
        }
    try:
        return WORKFLOW.invoke(
            question=q,
            user_id=req.user.id,
            role=req.user.role,
            conversation_id=req.conversation_id,
        )
    except Exception:
        return {
            "answer": "I couldn't clearly understand that query — could you rephrase it or mention the claim or policy number?",
            "value": None,
            "citations": [],
            "graph_trace": ["error_fallback"],
            "latency_ms": 0,
        }


@app.post("/voice/transcribe")
async def voice_transcribe(file: UploadFile = File(...)) -> JSONResponse:
    """Server-side Whisper STT endpoint for Voice AI (D9 + Hinglish fallback)."""
    audio_bytes = await file.read()
    text = llm_router.transcribe_audio_bytes(audio_bytes, filename=file.filename or "recording.wav")
    if not text:
        return JSONResponse(
            status_code=200,
            content={"text": "", "note": "Configure GROQ_API_KEY for server-side Whisper, or use browser Web Speech API."},
        )
    return JSONResponse(status_code=200, content={"text": text})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
