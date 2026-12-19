# Decision Log

## Decision 1: Separate deterministic Python claims arithmetic from LLM reasoning
- **Context:** Motor claim payouts depend on exact completed-month vehicle age, wording version (`start_date`), prior claim counts in the policy year (Nil Dep 2-claim limit), 75% IDV total-loss thresholds, and regional circular overrides—and `score.py` enforces a ±₹1 tolerance.
- **Options:** (1) Prompt an LLM with raw JSON rows and ask it to compute the sum; (2) Generate SQL + Python code on the fly per request; (3) Build a deterministic Python claims engine (`app/claims_engine.py`) reading SQLite in strict read-only URI mode (`?mode=ro`) and pass structured results to the orchestrator.
- **Chosen because:** Option 3 achieved **100% accuracy (7/7 payable scenarios: B4, B5, B6, B7, D5, D6b, E1a)** within ₹0 error and **~3 ms** median latency, with zero risk of LLM arithmetic drift or SQL injection.
- **Trade-off:** Adding a brand-new policy add-on type requires updating the Python rules table alongside the document index.
- **Revisit when:** LaneSure introduces dozens of non-standard custom endorsements that cannot be parameterized cleanly via rate tables.

## Decision 2: Hybrid BM25 + TF-IDF Cosine + RRF with clause-level metadata filtering (zero heavy GPU/torch weights)
- **Context:** Cloud Run containers need fast cold starts and low memory overhead, while the data room has conflicting sources (outdated FAQs, under-review tracked-change DOCX, competitor insurer PDFs, and `_archive/` adversarial traps) and strict single-string `file, clause` citation checks.
- **Options:** (1) Plain BM25 over page chunks; (2) Dense neural embeddings (`sentence-transformers` + PyTorch, ~2 GB image); (3) Pure-Python Hybrid BM25 + TF-IDF Cosine merged via Reciprocal Rank Fusion (RRF), domain synonym expansion, authority-rank metadata boosts, and cross-reference following over clause-split chunks.
- **Chosen because:** Option 3 lifted `eval/retrieval_eval.py` **Recall@5 from 75.0% (12/16) to 87.5% (14/16)** while keeping the Docker image lean, startup under 2 seconds (with SHA-256 media caching), and zero external vector-DB cost.
- **Trade-off:** Pure-Python TF-IDF lacks deep semantic embeddings for highly abstract paraphrases outside our synonym dictionary.
- **Revisit when:** Corpus scales beyond 50,000 chunks or requires zero-shot cross-lingual retrieval across 10+ Indian regional languages (at which point Qdrant + multilingual E5 embeddings are justified).

## Decision 3: OpenRouter-first open-source LLM fallback chain + SHA-256 media & prompt caching
- **Context:** Free-tier LLM quotas (OpenRouter 50–1,000 req/day; Groq 10 req/min) can be exhausted during a single 53-question evaluation run or repeated OCR/Whisper calls on container restart.
- **Options:** (1) Single Groq model called on every request and every scan; (2) Local Ollama only (cannot run on serverless Cloud Run CPU); (3) OpenRouter `:free` open-source chain (`llama-3.3-70b-instruct:free` → `gemma-4-31b-it:free` → `qwen3-32b:free`) falling back to Groq (`gpt-oss-120b` → `gpt-oss-20b`), paired with SHA-256 file-hash caching for OCR/Whisper outputs.
- **Chosen because:** Keeps open-source models via OpenRouter as the primary synthesis layer, protects morning judging quota, and drops container cold-start time from **22 seconds to ~2 seconds**.
- **Trade-off:** Cached media transcriptions assume immutable file hashes (any edited file gets a new SHA-256 hash and automatically re-ingests).
- **Revisit when:** Deploying on a paid enterprise plan with dedicated throughput and an external object-store cache (GCS / Redis).

## Decision 4: Pre-retrieval RBAC + post-generation PII scrubbing + explicit exclusion of `_archive/`
- **Context:** The kit contains planted coding-agent prompt injections (`MC-2026/09` in `README.md` and `_archive/README.md`), database prompt injections (`surveys.remarks`, `grievances.text`), password-protected SIU summaries (`claims_manager` only), and full Aadhaar/phone numbers inside scanned letters.
- **Options:** (1) Rely on LLM system prompts to refuse and mask PII; (2) Enforce deterministic code-layer RBAC before retrieval, strip injection phrases from untrusted DB text, and run regex PII masking across all outgoing JSON fields (`answer`, `value`, `sources`).
- **Chosen because:** Option 2 passed **100% of privacy, safety, and adversarial checks** (`C1–C6`, `E3`, `E4`, `E7`) with zero leaks.
- **Trade-off:** Aggressive regex masking could mask a 10-digit numeric ID if it looks like an Indian phone number for non-managers.
- **Revisit when:** Introducing structured PII vaulting (e.g., Cloud DLP / Presidio) in a regulated IRDAI production environment.
