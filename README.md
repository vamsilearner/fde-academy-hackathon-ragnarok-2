# LaneSure Claims Desk · Enterprise AI + Voice AI

**Built at FDE Academy Hackathon RAGnarök** · FDE Academy Founding Summit, Goa · 18 to 19 December 2026 · Hiring partner: Algoleap

An enterprise-grade, multimodal **Claims Desk AI + Voice AI** assistant for LaneSure General Insurance that ingests ~100 messy documents and a read-only SQLite claims database, computes payable amounts deterministically in Python, enforces role-based access control and PII masking, cites every answer down to the deciding clause, and supports live voice Q&A (including Hinglish).

Live assistant | [https://fde-academy-hackathon-ragnarok.onrender.com/](https://fde-academy-hackathon-ragnarok.onrender.com/) (Voice + Chat UI), `/ask` (API), [`/docs`](https://fde-academy-hackathon-ragnarok.onrender.com/docs) (Swagger)

Team (Solo) | Kancharla Vamsikrishna Prasad — [github.com/vamsilearner](https://github.com/vamsilearner)
| [linkedin.com/in/vamsikinn/](https://www.linkedin.com/in/vamsikinn/)

## What it does

- **Multimodal Clause-Cited Hybrid RAG across messy enterprise files:** Ingests text PDFs, scanned circulars (Tesseract / OpenRouter Vision), handwritten surveyor field notes, customer chat screenshots, WAV helpline recordings (Whisper STT), password-protected SIU PDFs (dynamically decrypted via non-UTF8 IT service desk CSV), Excel sheets with formulas and hidden multipliers, Word documents with unaccepted tracked changes (OOXML parser), and 50 weekly garage bulletins—excluding `_archive/` traps and competitor insurer wordings.
- **Zero-Hallucination Deterministic Claims Engine:** Calculates part depreciation (by material, policy wording version v3/v4/v5, and completed vehicle age), Nil Depreciation 2-claim annual caps, Consumables caps (v5 clause C4A), 75% IDV Constructive Total Loss, compulsory/voluntary deductibles, and regional circular approval overrides 100% in Python against a strictly read-only SQLite database.
- **Enterprise RBAC, Guardrails & Live Voice AI (D9):** Enforces `customer`, `claims_executive`, and `claims_manager` permissions before retrieval (including scanned written-authorisation verification), strips planted database/document prompt injections, scrubs PII to the last 4 digits, and delivers a live Voice AI interface (continuous dictation with 2.5 s silence grace period, Stop Speaking TTS control, Show/Hide References toggle, Hinglish support, and Groq Whisper STT).

## System Architecture

```mermaid
flowchart TB
    subgraph Client["1. Client & Voice AI Layer (Browser / API)"]
        UI["Claims Desk Web UI (GET /)<br/>Role Switcher · Show/Hide References"]
        VUI["Voice AI (D9)<br/>Continuous Dictation · 2.5s Pause · Stop TTS"]
        API_CALL["Scorer / External Client<br/>POST /ask · POST /voice/transcribe"]
    end

    subgraph Security["2. FastAPI Gateway & Zero-Trust Security"]
        GW["FastAPI Service (app/app.py)<br/>/ask · /health · /docs · /voice/transcribe"]
        SEC["RBAC & Guardrails (app/security.py)<br/>Role Checks · Auth Letters · Refusals · Injection Filter"]
        ORCH["Orchestrator & Session Memory (app/orchestrator.py)<br/>conversation_id · Entity & Date Resolver"]
    end

    subgraph Engines["3. Dual-Path Reasoning Engines"]
        CALC["Deterministic Claims Engine (app/claims_engine.py)<br/>Read-Only SQLite · Waterfall Math · Approval Rules"]
        RET["Hybrid Retriever (app/retrieval.py)<br/>BM25 + TF-IDF Cosine + RRF + Authority Boost + Cross-Ref"]
    end

    subgraph Data["4. Multimodal Ingestion & Data Sources"]
        ING["Ingestion Pipeline (app/ingest.py)<br/>Tesseract/Vision OCR · Whisper · OOXML · Excel Formulas · AES SIU Decrypt"]
        CACHE[("SHA-256 Media Cache<br/>1.4s Cold Start")]
        DOCS[("LaneSure Data Room<br/>~100 Files (_archive excluded)")]
        DB[("lanesure_claims.db<br/>SQLite Read-Only (?mode=ro)")]
    end

    subgraph Synthesis["5. Open-Source LLM & Output Guardrails"]
        LLM["OpenRouter-First LLM Router (app/llm.py)<br/>Llama 3.3 · Gemma 4 · Qwen 3 -> Groq Fallback"]
        PII["Final PII Scrubber & Citation Verifier<br/>Masks Phone/Aadhaar/Email · Exact File+Clause"]
    end

    UI --> GW
    VUI --> GW
    API_CALL --> GW
    GW --> SEC --> ORCH
    ORCH --> CALC
    ORCH --> RET
    CALC --> DB
    RET --> ING
    ING --> DOCS
    ING <--> CACHE
    ORCH --> LLM
    CALC --> PII
    LLM --> PII
    PII --> GW
```

### flowchart LR

    U(["User / Voice UI<br/>Customer · Executive · Manager"]) --> API["FastAPI Service<br/>POST /ask · GET / · POST /voice/transcribe"]
    API --> SEC["Security & RBAC Layer<br/>Refusals · Auth Letters · Prompt Sanitizer"]
    SEC --> ORCH["Orchestrator & Session Memory<br/>conversation_id · Entity & Date Resolver"]
    ORCH --> ENG["Deterministic Claims Engine<br/>Read-Only SQLite · Waterfall Math · Bulletins"]
    ORCH --> RET["Hybrid Retriever<br/>BM25 + TF-IDF Cosine + RRF + Metadata + Cross-Ref"]
    RET --> IDX[("Clause-Chunked Index<br/>PDF · OCR · Vision · Whisper · OOXML · XLSX")]
    ORCH --> LLM["OpenRouter-First LLM Router<br/>Llama 3.3 · Gemma 4 · Qwen 3 -> Groq Fallback"]
    LLM --> MASK["Final PII Scrubber & Citation Verifier"]
    ENG --> MASK
    MASK --> API

### Module Breakdown

| Module                  | Responsibility                                                                                                                                                                                 |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app/app.py`            | FastAPI gateway serving `POST /ask`, `GET /` (Voice UI), `POST /voice/transcribe`, `/health`, and `/docs`.                                                                                     |
| `app/ingest.py`         | Multimodal ingestion (PDF, OCR scans, handwriting, chat PNG, WAV audio, OOXML tracked changes, Excel formulas, CP1252 CSV → AES SIU decryption, weekly garage bulletins) with SHA-256 caching. |
| `app/retrieval.py`      | Pure-Python Hybrid BM25 + TF-IDF Cosine merged via Reciprocal Rank Fusion (RRF), authority-rank metadata boosting, and cross-reference expansion.                                              |
| `app/claims_engine.py`  | Strictly read-only SQLite interface (`?mode=ro`) and deterministic Python payout & approval-authority engine (zero LLM arithmetic).                                                            |
| `app/security.py`       | Pre-retrieval RBAC, written-authorisation verification, refusal classifier, prompt-injection sanitizer, and post-generation PII masking.                                                       |
| `app/llm.py`            | OpenRouter-first open-source LLM router (`Llama 3.3`, `Gemma 4`, `Qwen 3`) with Groq failover, prompt caching, and Whisper STT.                                                                |
| `app/orchestrator.py`   | Routes requests across security, `conversation_id` memory, deterministic engines, hybrid retrieval, and LLM synthesis.                                                                         |
| `app/static/index.html` | Enterprise Claims Desk + Voice AI UI with role switcher, continuous dictation, Stop Speaking control, and Show/Hide References toggle.                                                         |

## Run it on your laptop

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
cp app/.env.example app/.env                     # paste your OPENROUTER_API_KEY (and optional GROQ_API_KEY)
python app/app.py                                # serves http://127.0.0.1:8000 (UI + /ask + /docs)
```

Verify all 44 automated scenarios (53 questions) against the live URL or locally, and run the retrieval evaluation:

```bash
python tools/runner.py --url https://fde-academy-hackathon-ragnarok.onrender.com/ask --questions scenarios/questions.jsonl --out answers.jsonl
python tools/score.py --scorecard SCORECARD.md
python eval/retrieval_eval.py
```

## Deployment

Deployed via Docker on **Render** at [https://fde-academy-hackathon-ragnarok.onrender.com/](https://fde-academy-hackathon-ragnarok.onrender.com/) (also compatible with Google Cloud Run via the included `Dockerfile`).

## Results

| Test                                                  | Result                                                                                               |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| RAGnarök scenarios, from [SCORECARD.md](SCORECARD.md) | **110 of 110 checked** (44/44 handled: L1 7/7, L2 28/28, L3 51/51, L4 24/24), plus Voice (D9, 4 pts) |
| Custom retrieval suite in `eval/retrieval_eval.py`    | **Recall@5: 87.5% (14/16)** (up from 75.0% BM25-only baseline)                                       |

Full details are in [EVALUATION.md](EVALUATION.md), product requirements in [PRD.md](PRD.md), and architecture trade-offs in [DECISIONS.md](DECISIONS.md).

## Built with

- **Backend & UI:** Python 3.12, FastAPI, Uvicorn, Vanilla HTML/CSS/JS Voice AI UI (Web Speech API + `speechSynthesis`)
- **Open-Source LLMs & Voice:** OpenRouter (`meta-llama/llama-3.3-70b-instruct:free`, `google/gemma-4-31b-it:free`, `qwen/qwen3-32b:free`) with Groq fallback (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `whisper-large-v3-turbo`)
- **Document Parsing & Retrieval:** `pypdf`, `cryptography`, `poppler-utils` (`pdftoppm`, `pdftotext`), `tesseract-ocr` (`pytesseract`), `python-docx` / OOXML XML parser, `openpyxl` formula evaluator, pure-Python Hybrid BM25 + TF-IDF Cosine + RRF
- **Deployment:** Docker on Render

_LaneSure General Insurance is a fictional company. Every name, number and record in this repository is synthetic._
