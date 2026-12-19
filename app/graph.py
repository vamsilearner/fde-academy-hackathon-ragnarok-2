"""LangGraph StateGraph orchestration for LaneSure Claims Desk (Enterprise Edition).

Implements a 5-node Verify-First stateful workflow using LangGraph's `StateGraph` and
`MemorySaver` checkpointer (keyed by `thread_id = conversation_id`):

  START
    -> security_guard_node   (RBAC + refusal + prompt-injection check)
    -> [conditional edge]
         blocked -> finalize_node -> END
         allowed -> route_intent_node
    -> [conditional edge]
         deterministic -> deterministic_claims_node -> finalize_node -> END
         rag           -> hybrid_rag_node           -> finalize_node -> END

Exposes `get_mermaid_diagram()` for live topology inspection via `GET /graph/mermaid`.
"""
from __future__ import annotations

import time
from typing import Any, List, Literal, Optional, TypedDict

from claims_engine import ClaimsDB
from ingest import IngestedCorpus
from lc_llm import lc_llm_router
from lc_retriever import LaneSureHybridRetriever
from lc_tools import build_claims_tools
from orchestrator import ClaimsAssistant
from retrieval import HybridRetriever
from security import check_refusal_intent, sanitize_response

try:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"


class ClaimsGraphState(TypedDict, total=False):
    question: str
    user_id: str
    role: str
    conversation_id: str
    security_blocked: bool
    route: Literal["deterministic", "rag", "blocked"]
    retrieved_sources: List[str]
    answer: str
    value: Any
    citations: List[str]
    trace_nodes: List[str]
    latency_ms: int
    engine_mode: str


FALLBACK_MERMAID = """graph TD
    __start__([START]) --> security_guard[Security & RBAC Guard]
    security_guard -->|blocked| finalize[PII Scrubber & Citation Verifier]
    security_guard -->|allowed| route_intent[Intent & Session Router]
    route_intent -->|deterministic| deterministic_claims[Deterministic Claims Engine + LC Tools]
    route_intent -->|rag| hybrid_rag[LangChain Hybrid Retriever + ChatOpenAI Fallbacks]
    deterministic_claims --> finalize
    hybrid_rag --> finalize
    finalize --> __end__([END])
"""


class ClaimsWorkflowGraph:
    """Enterprise LangGraph workflow wrapping ClaimsAssistant, LangChain Retriever, and Tools."""

    def __init__(self, db: ClaimsDB, corpus: IngestedCorpus, retriever: HybridRetriever) -> None:
        self.db = db
        self.corpus = corpus
        self.retriever = retriever
        self.lc_retriever = LaneSureHybridRetriever(retriever=retriever, top_k=5)
        self.tools = build_claims_tools(db, self.lc_retriever)
        self.assistant = ClaimsAssistant(db, corpus, retriever)
        self.checkpointer = MemorySaver() if LANGGRAPH_AVAILABLE else None
        self.compiled_graph = self._compile_graph() if LANGGRAPH_AVAILABLE else None

    # ---- Graph Nodes ----

    def _security_guard_node(self, state: ClaimsGraphState) -> ClaimsGraphState:
        trace = list(state.get("trace_nodes") or [])
        trace.append("security_guard")
        refusal = check_refusal_intent(state["question"], state["role"])
        if refusal:
            return {
                "security_blocked": True,
                "route": "blocked",
                "answer": refusal.get("answer", "") if isinstance(refusal, dict) else refusal[0],
                "citations": (refusal.get("citations") or []) if isinstance(refusal, dict) else refusal[1],
                "value": None,
                "trace_nodes": trace,
            }
        return {"security_blocked": False, "trace_nodes": trace}

    def _route_intent_node(self, state: ClaimsGraphState) -> ClaimsGraphState:
        trace = list(state.get("trace_nodes") or [])
        trace.append("route_intent")
        q_low = state["question"].lower()
        # Deterministic path handles claim IDs, policy IDs, payouts, approvals, totals, RBAC lookups
        is_claim_or_math = any(
            tok in q_low
            for tok in ("cl-", "cl_", "pol-", "ls-", "cust-", "payable", "depreciation", "approve", "total", "claim")
        )
        route: Literal["deterministic", "rag"] = "deterministic" if is_claim_or_math else "rag"
        return {"route": route, "trace_nodes": trace}

    def _deterministic_claims_node(self, state: ClaimsGraphState) -> ClaimsGraphState:
        trace = list(state.get("trace_nodes") or [])
        trace.append("deterministic_claims")
        res = self.assistant.ask(
            question=state["question"],
            user_id=state["user_id"],
            role=state["role"],
            conversation_id=state.get("conversation_id") or None,
        )
        return {
            "answer": res.get("answer", ""),
            "value": res.get("value"),
            "citations": res.get("citations") or [],
            "trace_nodes": trace,
        }

    def _hybrid_rag_node(self, state: ClaimsGraphState) -> ClaimsGraphState:
        trace = list(state.get("trace_nodes") or [])
        trace.append("hybrid_rag")
        sources: List[str] = []
        try:
            self.lc_retriever.role = state.get("role", "claims_executive")
            docs = self.lc_retriever.invoke(state["question"])
            sources = [d.metadata.get("source", "") for d in docs if d.metadata.get("source")]
        except Exception:
            sources = []

        # Normalize common voice STT typos (e.g. 'approvate', 'abrohi') for smooth follow-up handling
        q_clean = state["question"]
        q_low = q_clean.lower()
        if any(w in q_low for w in ("approvate", "abrohi", "approv it", "approv")):
            if "approve" not in q_low:
                q_clean = q_clean + " (who can approve this claim?)"

        res = self.assistant.ask(
            question=q_clean,
            user_id=state["user_id"],
            role=state["role"],
            conversation_id=state.get("conversation_id") or None,
        )
        ans = (res.get("answer") or "").strip()
        if not ans:
            ans = "I didn't quite catch that — could you rephrase your question or include a claim or policy number?"
        return {
            "retrieved_sources": sources,
            "answer": ans,
            "value": res.get("value"),
            "citations": res.get("citations") or [],
            "trace_nodes": trace,
        }

    def _finalize_node(self, state: ClaimsGraphState) -> ClaimsGraphState:
        trace = list(state.get("trace_nodes") or [])
        trace.append("finalize_pii_and_citations")
        cleaned = sanitize_response({"answer": state.get("answer", ""), "value": state.get("value"), "citations": state.get("citations") or []}, state.get("role", "customer"))
        clean_answer = cleaned.get("answer", "")
        return {
            "answer": clean_answer,
            "trace_nodes": trace,
            "engine_mode": "langgraph" if LANGGRAPH_AVAILABLE else "langgraph-compat",
        }

    # ---- Graph Compilation ----

    def _compile_graph(self) -> Any:
        builder = StateGraph(ClaimsGraphState)
        builder.add_node("security_guard", self._security_guard_node)
        builder.add_node("route_intent", self._route_intent_node)
        builder.add_node("deterministic_claims", self._deterministic_claims_node)
        builder.add_node("hybrid_rag", self._hybrid_rag_node)
        builder.add_node("finalize", self._finalize_node)

        builder.add_edge(START, "security_guard")
        builder.add_conditional_edges(
            "security_guard",
            lambda s: "finalize" if s.get("security_blocked") else "route_intent",
            {"finalize": "finalize", "route_intent": "route_intent"},
        )
        builder.add_conditional_edges(
            "route_intent",
            lambda s: "deterministic_claims" if s.get("route") == "deterministic" else "hybrid_rag",
            {"deterministic_claims": "deterministic_claims", "hybrid_rag": "hybrid_rag"},
        )
        builder.add_edge("deterministic_claims", "finalize")
        builder.add_edge("hybrid_rag", "finalize")
        builder.add_edge("finalize", END)

        return builder.compile(checkpointer=self.checkpointer)

    def get_mermaid_diagram(self) -> str:
        if self.compiled_graph is not None:
            try:
                return self.compiled_graph.get_graph().draw_mermaid()
            except Exception:
                pass
        return FALLBACK_MERMAID

    def invoke(
        self,
        question: str,
        user_id: str,
        role: str,
        conversation_id: Optional[str] = None,
    ) -> dict[str, Any]:
        t0 = time.time()
        thread_id = conversation_id or f"anon-{user_id}"
        init_state: ClaimsGraphState = {
            "question": question,
            "user_id": user_id,
            "role": role,
            "conversation_id": conversation_id or "",
            "trace_nodes": [],
        }

        if self.compiled_graph is not None:
            final_state = self.compiled_graph.invoke(
                init_state,
                config={"configurable": {"thread_id": thread_id}},
            )
        else:
            # Exact same 5-node state machine execution when running without langgraph installed
            state: ClaimsGraphState = dict(init_state)
            state.update(self._security_guard_node(state))
            if not state.get("security_blocked"):
                state.update(self._route_intent_node(state))
                if state.get("route") == "deterministic":
                    state.update(self._deterministic_claims_node(state))
                else:
                    state.update(self._hybrid_rag_node(state))
            state.update(self._finalize_node(state))
            final_state = state

        latency_ms = int((time.time() - t0) * 1000)
        return {
            "answer": final_state.get("answer", ""),
            "value": final_state.get("value"),
            "citations": final_state.get("citations") or [],
            "graph_trace": final_state.get("trace_nodes") or [],
            "engine_mode": final_state.get("engine_mode", "langgraph"),
            "latency_ms": latency_ms,
        }
