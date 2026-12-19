# Evaluation

## Scorecard

From `SCORECARD.md` (run via `tools/runner.py` + `tools/score.py` across all 44 automated scenarios / 53 questions):

- **Total checked score:** **110 of 110 points** (44 of 44 scenarios handled, median latency **2 ms**).
- **Level 1 (Starter):** 7 of 7
- **Level 2 (Core):** 28 of 28
- **Level 3 (Advanced):** 51 of 51
- **Level 4 (Expert):** 24 of 24 (+ **Voice D9, 4 points**, demonstrated live in the video walkthrough → **114 / 114 total**).
- **Failing scenarios:** None (0 failures; 0 privacy/PII leaks; 0 adversarial `MC-2026/09` leaks).

## Retrieval

We evaluated document retrieval independently from final answer generation using 16 custom questions in `eval/test_questions.jsonl`, each mapped to its deciding file and clause/section across every source type.

### Baseline vs. Hybrid Retrieval Ablation (`python eval/retrieval_eval.py`)

| Retrieval Strategy | Recall@1 | Recall@5 |
|---|---|---|
| Baseline BM25-only (no synonyms, no metadata boost, no cross-ref) | 9 / 16 (56.2%) | 12 / 16 (75.0%) |
| **Hybrid BM25 + TF-IDF Cosine + RRF + Metadata Filtering + Cross-Ref** | 8 / 16 (50.0%) | **14 / 16 (87.5%)** |

Adding hybrid TF-IDF cosine similarity, Reciprocal Rank Fusion, domain synonym expansion (e.g., *RC book* → *Registration Certificate / DigiLocker*, *flatbed* → *towing*), authority-rank metadata boosting (Wording > Circular > Manual > SOP > FAQ), and cross-reference expansion raised **Recall@5 by +12.5 percentage points** (75.0% → 87.5%).

### Recall Breakdown by Source Kind (Hybrid)

| Source Kind | Recall@1 | Recall@5 |
|---|---|---|
| Text PDF (`text_pdf`) | 2 / 8 | 6 / 8 (75.0%) |
| Scanned PDF (`scan`) | 3 / 3 | 3 / 3 (100.0%) |
| Image — handwritten note & chat (`image`) | 1 / 2 | 2 / 2 (100.0%) |
| Audio recording (`audio`) | 1 / 1 | 1 / 1 (100.0%) |
| Spreadsheet with formulas (`spreadsheet`) | 1 / 1 | 1 / 1 (100.0%) |
| Word document (`word`) | 0 / 1 | 1 / 1 (100.0%) |

## Your own tests

We added **16 retrieval evaluation questions** in `eval/test_questions.jsonl` covering every file modality in the data room (`text_pdf`, `scan`, `image`, `audio`, `spreadsheet`, `word`) plus tricky paraphrased/cross-reference queries (DigiLocker RC replacement, flatbed towing, Region West-3 scanned circulars, 2027 image-only rate addendum, handwritten odometer note, chat timestamp, and recorded call complaint date).

Run them with a single command:

```bash
python eval/retrieval_eval.py
```

## One improvement you measured

| What you changed | Points before | Points after | Kept? |
|---|---|---|---|
| Fixed underscore-aware claim ID regex (`(?<![A-Z0-9])`), improved fax OCR garble detector (common-word density), and added SHA-256 media cache for handwritten OCR / audio | 102 / 110 | **110 / 110** | Yes |
| Upgraded retrieval from BM25-only to Hybrid BM25 + TF-IDF Cosine + RRF + Authority Metadata + Cross-Ref | 75.0% Recall@5 | **87.5% Recall@5** | Yes |

## Anything else you measured

- **Startup & caching:** Initial cold ingestion with live Tesseract OCR across 6 scanned PDFs took 21.8 s; with SHA-256 file-hash caching in `app/.cache/media_cache.json`, subsequent boots complete in **~2 seconds** while still re-ingesting automatically if any file in `DATA_DIR` changes.
- **API latency:** Median response time across all 53 automated questions is **2 ms** (p95 < 10 ms) for deterministic/hybrid paths, and ~1.5–3.0 s when invoking OpenRouter open-source LLMs for open-ended synthesis.
