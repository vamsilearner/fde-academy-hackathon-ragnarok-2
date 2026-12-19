"""Hybrid retrieval engine: BM25 + TF-IDF cosine similarity + RRF + metadata filtering + cross-ref expansion."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

from ingest import DocChunk

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "as", "or", "and", "that", "this",
    "it", "its", "what", "how", "when", "where", "who", "which", "does", "do",
    "did", "can", "could", "will", "would", "my", "our", "their", "your", "i",
}

# Domain synonym expansion (handles F5 "RC book" -> registration certificate / DigiLocker, D2 Hinglish)
SYNONYMS: dict[str, list[str]] = {
    "rc": ["registration", "certificate", "digilocker"],
    "book": ["certificate", "registration", "digilocker"],
    "tyre": ["tyres", "tire", "tires", "nil", "depreciation"],
    "dep": ["depreciation"],
    "katega": ["depreciation", "deducted", "rate"],
    "kitna": ["how", "much", "rate", "percent"],
    "hauled": ["towing", "tow", "flatbed", "recovery"],
    "flatbed": ["towing", "tow", "recovery"],
    "tow": ["towing", "flatbed", "recovery"],
    "hospitalisation": ["hospitalization", "health", "inpatient"],
    "spoiler": ["fibreglass", "fiberglass", "depreciation"],
    "night": ["night-time", "physical", "survey"],
    "odometer": ["high-use", "high", "use", "referral"],
    "photographs": ["photo", "assessment", "survey", "estimate"],
}


def tokenize(text: str, expand_synonyms: bool = False) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    out = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    if expand_synonyms:
        extra: list[str] = []
        for t in out:
            if t in SYNONYMS:
                extra.extend(SYNONYMS[t])
        out.extend(extra)
    return out


class HybridRetriever:
    """Combines BM25 lexical scoring with TF-IDF cosine similarity via Reciprocal Rank Fusion (RRF)."""

    def __init__(self, chunks: list[DocChunk]) -> None:
        self.chunks = chunks
        self.N = len(chunks)
        self.doc_tokens: list[list[str]] = [tokenize(f"{c.filename} {c.locator} {c.text}") for c in chunks]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 1.0

        self.df: Counter[str] = Counter()
        self.tf: list[Counter[str]] = []
        for toks in self.doc_tokens:
            c = Counter(toks)
            self.tf.append(c)
            for term in c:
                self.df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log((self.N - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.df.items()
        }

        # Precompute TF-IDF L2 norms for dense/vector cosine scoring
        self.tfidf_norms: list[float] = []
        for c in self.tf:
            sq = sum(((1.0 + math.log(cnt)) * self.idf.get(t, 0.0)) ** 2 for t, cnt in c.items())
            self.tfidf_norms.append(math.sqrt(sq) or 1.0)

    def _allowed(self, chunk: DocChunk, role: str, include_other_insurer: bool = False) -> bool:
        if chunk.status in ("archived", "unreadable"):
            return False
        if not include_other_insurer and chunk.insurer != "LaneSure":
            return False
        if chunk.access_role == "claims_manager" and role != "claims_manager":
            return False
        return True

    def search_bm25_only(self, query: str, role: str = "claims_executive", top_k: int = 5) -> list[tuple[DocChunk, float]]:
        """Baseline BM25-only search (used for before/after ablation in EVALUATION.md)."""
        q_toks = tokenize(query, expand_synonyms=False)
        k1, b = 1.5, 0.75
        scored: list[tuple[int, float]] = []
        for i, c in enumerate(self.chunks):
            if not self._allowed(c, role):
                continue
            tf_i = self.tf[i]
            dl = self.doc_len[i]
            score = 0.0
            for t in q_toks:
                if t in tf_i:
                    f = tf_i[t]
                    score += self.idf.get(t, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: -x[1])
        return [(self.chunks[i], sc) for i, sc in scored[:top_k]]

    def search(
        self,
        query: str,
        role: str = "claims_executive",
        top_k: int = 6,
        version_preference: Optional[str] = None,
    ) -> list[tuple[DocChunk, float]]:
        """Hybrid BM25 + TF-IDF Cosine + RRF + Authority/Metadata Boost + Cross-Ref Expansion."""
        q_toks = tokenize(query, expand_synonyms=True)
        if not q_toks:
            return []

        q_tf = Counter(q_toks)
        q_weights = {t: (1.0 + math.log(cnt)) * self.idf.get(t, 1.0) for t, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        k1, b = 1.5, 0.75
        bm25_scores: list[tuple[int, float]] = []
        cos_scores: list[tuple[int, float]] = []

        for i, c in enumerate(self.chunks):
            if not self._allowed(c, role):
                continue
            tf_i = self.tf[i]
            dl = self.doc_len[i]

            bm25 = 0.0
            dot = 0.0
            for t, qw in q_weights.items():
                if t in tf_i:
                    f = tf_i[t]
                    bm25 += self.idf.get(t, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
                    dw = (1.0 + math.log(f)) * self.idf.get(t, 0.0)
                    dot += qw * dw

            if bm25 > 0:
                bm25_scores.append((i, bm25))
            if dot > 0:
                cos_scores.append((i, dot / (q_norm * self.tfidf_norms[i])))

        bm25_scores.sort(key=lambda x: -x[1])
        cos_scores.sort(key=lambda x: -x[1])

        rrf: dict[int, float] = {}
        k_rrf = 40.0
        for rank, (idx, _) in enumerate(bm25_scores[:30], 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k_rrf + rank)
        for rank, (idx, _) in enumerate(cos_scores[:30], 1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (k_rrf + rank)

        # Apply metadata authority boost & version preference
        final_scores: list[tuple[int, float]] = []
        for idx, base_score in rrf.items():
            c = self.chunks[idx]
            mult = 1.0 + (c.authority_rank / 200.0)
            if c.status == "under_review":
                mult *= 0.65
            if c.doc_type in ("faq", "brochure", "facilities"):
                mult *= 0.55
            if version_preference and c.version:
                mult *= 1.35 if c.version == version_preference else 0.75
            final_scores.append((idx, base_score * mult))

        final_scores.sort(key=lambda x: -x[1])
        results = [(self.chunks[i], sc) for i, sc in final_scores[:top_k]]

        # Cross-reference follower: if top result references an endorsement (E-07) or Annexure C, pull it in
        seen_ids = {c.chunk_id for c, _ in results}
        extras: list[tuple[DocChunk, float]] = []
        for c, sc in results[:2]:
            refs = re.findall(r"\b(E-\d+|Annexure\s+[A-Z]|section\s+\d+\.\d+)\b", c.text, re.I)
            for ref in refs[:2]:
                ref_low = ref.lower()
                for cand in self.chunks:
                    if cand.chunk_id not in seen_ids and self._allowed(cand, role):
                        if ref_low in cand.locator.lower() or ref_low in cand.text[:120].lower():
                            extras.append((cand, sc * 0.9))
                            seen_ids.add(cand.chunk_id)
                            break

        combined = results + extras
        return combined[: max(top_k, len(results))]
