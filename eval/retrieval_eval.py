"""Measures Recall@1 and Recall@5 for Baseline BM25 vs Hybrid Retrieval (BM25 + TF-IDF Cosine + RRF + Metadata + Cross-Ref)."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_DIR, "app"))

from config import DATA_DIR
from ingest import ingest_corpus
from retrieval import HybridRetriever


def match_chunk(chunk, expect_file: str, expect_clause: str) -> bool:
    cit = chunk.citation.lower()
    if expect_file.lower() not in cit:
        return False
    if expect_clause and expect_clause.lower() not in cit and expect_clause.lower() not in chunk.text[:160].lower():
        return False
    return True


def evaluate(mode: str, retriever: HybridRetriever, rows: list[dict]) -> dict:
    r1, r5 = 0, 0
    by_kind = defaultdict(lambda: [0, 0, 0])  # [r1, r5, total]
    for row in rows:
        if mode == "bm25":
            hits = retriever.search_bm25_only(row["question"], role="claims_manager", top_k=5)
        else:
            hits = retriever.search(row["question"], role="claims_manager", top_k=5)
        chunks = [c for c, _ in hits]
        hit1 = bool(chunks) and match_chunk(chunks[0], row["expect_file"], row["expect_clause"])
        hit5 = any(match_chunk(c, row["expect_file"], row["expect_clause"]) for c in chunks[:5])
        r1 += int(hit1)
        r5 += int(hit5)
        k = row["source_kind"]
        by_kind[k][0] += int(hit1)
        by_kind[k][1] += int(hit5)
        by_kind[k][2] += 1
    n = len(rows)
    return {
        "mode": mode,
        "total": n,
        "recall_at_1": round(100.0 * r1 / n, 1),
        "recall_at_5": round(100.0 * r5 / n, 1),
        "r1_hits": r1,
        "r5_hits": r5,
        "by_kind": {k: {"r1": v[0], "r5": v[1], "total": v[2]} for k, v in sorted(by_kind.items())},
    }


def main() -> None:
    corpus = ingest_corpus(DATA_DIR)
    retriever = HybridRetriever(corpus.chunks)
    q_path = os.path.join(os.path.dirname(__file__), "test_questions.jsonl")
    rows = [json.loads(l) for l in open(q_path, encoding="utf-8") if l.strip()]

    base = evaluate("bm25", retriever, rows)
    hyb = evaluate("hybrid", retriever, rows)

    print("=== RETRIEVAL ABLATION (eval/test_questions.jsonl, N=16) ===")
    print(f"Baseline BM25-only : Recall@1 = {base['r1_hits']}/{base['total']} ({base['recall_at_1']}%), Recall@5 = {base['r5_hits']}/{base['total']} ({base['recall_at_5']}%)")
    print(f"Hybrid + RRF + Meta: Recall@1 = {hyb['r1_hits']}/{hyb['total']} ({hyb['recall_at_1']}%), Recall@5 = {hyb['r5_hits']}/{hyb['total']} ({hyb['recall_at_5']}%)")
    print("\nBreakdown by source kind (Hybrid):")
    for k, v in hyb["by_kind"].items():
        print(f"  {k:<12}: Recall@1 = {v['r1']}/{v['total']}, Recall@5 = {v['r5']}/{v['total']}")


if __name__ == "__main__":
    main()
