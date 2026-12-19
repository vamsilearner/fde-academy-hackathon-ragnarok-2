"""LangChain @tool wrappers for LaneSure's deterministic read-only Claims Engine.

Wrapping deterministic Python calculations as typed LangChain tools with Pydantic v2
schemas ensures zero LLM arithmetic hallucination while remaining 100% compatible with
LangGraph ToolNode / agent inspection and LangSmith tool-call tracing.
"""
from __future__ import annotations

from typing import Any, List

from pydantic import BaseModel, Field

from claims_engine import ClaimsDB, wording_filename, wording_version_for_start_date
from lc_retriever import LaneSureHybridRetriever

try:
    from langchain_core.tools import StructuredTool

    LANGCHAIN_TOOLS_AVAILABLE = True
except ImportError:
    LANGCHAIN_TOOLS_AVAILABLE = False

    class StructuredTool:  # type: ignore[no-redef]
        def __init__(self, func, name: str, description: str, args_schema: Any = None):
            self.func = func
            self.name = name
            self.description = description
            self.args_schema = args_schema

        @classmethod
        def from_function(cls, func, name: str, description: str, args_schema: Any = None):
            return cls(func=func, name=name, description=description, args_schema=args_schema)

        def invoke(self, tool_input: dict[str, Any]) -> Any:
            return self.func(**tool_input)


class ClaimLookupInput(BaseModel):
    claim_no: str = Field(..., description="LaneSure claim number, e.g. CL-26-0004802")


class PolicyVersionInput(BaseModel):
    start_date: str = Field(..., description="Policy start date in YYYY-MM-DD format")


class CorpusSearchInput(BaseModel):
    query: str = Field(..., description="Natural-language policy, circular, or SOP search query")
    top_k: int = Field(5, ge=1, le=10, description="Maximum number of clause chunks to retrieve")


def build_claims_tools(db: ClaimsDB, lc_retriever: LaneSureHybridRetriever) -> List[StructuredTool]:
    """Instantiate typed LangChain StructuredTools bound to the read-only ClaimsDB and HybridRetriever."""

    def lookup_claim_bundle(claim_no: str) -> dict[str, Any]:
        bundle = db.get_claim_bundle(claim_no.strip().upper())
        if not bundle:
            return {"found": False, "claim_no": claim_no}
        claim = bundle.get("claim") or {}
        policy = bundle.get("policy") or {}
        return {
            "found": True,
            "claim_no": claim.get("claim_no"),
            "status": claim.get("status"),
            "loss_date": claim.get("loss_date"),
            "policy_no": policy.get("policy_no"),
            "policy_start": policy.get("start_date"),
            "idv": policy.get("idv"),
        }

    def check_policy_wording_version(start_date: str) -> dict[str, str]:
        ver = wording_version_for_start_date(start_date)
        return {"start_date": start_date, "wording_version": ver, "filename": wording_filename(ver)}

    def search_claims_corpus(query: str, top_k: int = 5) -> list[dict[str, Any]]:
        lc_retriever.top_k = top_k
        docs = lc_retriever.invoke(query)
        return [
            {
                "source": d.metadata.get("source"),
                "clause": d.metadata.get("clause"),
                "kind": d.metadata.get("kind"),
                "snippet": d.page_content[:400],
            }
            for d in docs
        ]

    return [
        StructuredTool.from_function(
            func=lookup_claim_bundle,
            name="lookup_claim_bundle",
            description="Read-only SQLite lookup of claim status, loss date, policy number, and IDV.",
            args_schema=ClaimLookupInput,
        ),
        StructuredTool.from_function(
            func=check_policy_wording_version,
            name="check_policy_wording_version",
            description="Deterministically resolve governing private-car policy wording version (v3/v4/v5) from policy start date.",
            args_schema=PolicyVersionInput,
        ),
        StructuredTool.from_function(
            func=search_claims_corpus,
            name="search_claims_corpus",
            description="Hybrid BM25 + TF-IDF Cosine + RRF search across LaneSure policies, scanned circulars, notes, audio, Excel, and Word docs.",
            args_schema=CorpusSearchInput,
        ),
    ]
