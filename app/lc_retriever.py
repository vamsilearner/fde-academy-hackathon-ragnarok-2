"""LangChain BaseRetriever adapter over LaneSure's Hybrid BM25 + TF-IDF Cosine + RRF Retriever.

Returns standard `langchain_core.documents.Document` objects with clause/source metadata
so downstream LangGraph nodes and LangSmith traces inspect typed retrieval spans.
"""
from __future__ import annotations

from typing import Any, List, Optional

from retrieval import HybridRetriever

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    LANGCHAIN_AVAILABLE = True
except ImportError:  # Offline test fallback when langchain-core is not installed
    LANGCHAIN_AVAILABLE = False

    class Document:  # type: ignore[no-redef]
        def __init__(self, page_content: str, metadata: Optional[dict[str, Any]] = None):
            self.page_content = page_content
            self.metadata = metadata or {}

    class BaseRetriever:  # type: ignore[no-redef]
        def invoke(self, query: str, config: Optional[dict[str, Any]] = None) -> List[Document]:
            return self._get_relevant_documents(query)

    CallbackManagerForRetrieverRun = Any  # type: ignore[misc,assignment]


class LaneSureHybridRetriever(BaseRetriever):
    """Enterprise LangChain BaseRetriever wrapping Hybrid BM25 + TF-IDF Cosine + RRF + Cross-Ref."""

    retriever: Any
    top_k: int = 5
    include_competitor: bool = False

    class Config:
        arbitrary_types_allowed = True

    def __init__(
        self,
        retriever: HybridRetriever,
        top_k: int = 5,
        include_competitor: bool = False,
        **kwargs: Any,
    ) -> None:
        if LANGCHAIN_AVAILABLE:
            super().__init__(
                retriever=retriever,
                top_k=top_k,
                include_competitor=include_competitor,
                **kwargs,
            )
        else:
            self.retriever = retriever
            self.top_k = top_k
            self.include_competitor = include_competitor

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        hits = self.retriever.search(
            query,
            top_k=self.top_k,
            include_competitor=self.include_competitor,
        )
        docs: List[Document] = []
        for rank, item in enumerate(hits, start=1):
            chunk = item[0] if isinstance(item, tuple) else item
            score = float(item[1]) if isinstance(item, tuple) and len(item) > 1 else 0.0
            docs.append(
                Document(
                    page_content=getattr(chunk, "text", str(chunk)),
                    metadata={
                        "source": getattr(chunk, "source", "unknown"),
                        "clause": getattr(chunk, "clause", ""),
                        "kind": getattr(chunk, "kind", "document"),
                        "chunk_id": getattr(chunk, "chunk_id", ""),
                        "rank": rank,
                        "rrf_score": round(score, 6),
                    },
                )
            )
        return docs
