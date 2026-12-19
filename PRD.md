# Product Requirements Document (PRD) — LaneSure Claims Desk AI

- **Problem:** LaneSure's claims desk handles 1,150+ active motor claims across 3,000 policies and ~100 heterogeneous documents (wordings v3/v4/v5, scanned circulars, weekly garage bulletins, handwritten notes, audio calls, and spreadsheets), causing slow manual lookups, inconsistent payout calculations, and compliance risks when superseded rules or unmasked PII leak.
- **Users and roles:**
  - **Customer (`customer`):** Queries own policies/claims (or another policyholder's claim only when explicitly named in a verified written authorisation letter on file). Sees no third-party data or internal SIU notes.
  - **Claims Executive (`claims_executive`):** Queries all policies, claims, garages, circulars, and payout calculations; phone numbers, emails, and Aadhaar numbers are masked to the last 4 characters; SIU case summaries are blocked.
  - **Claims Manager (`claims_manager`):** Full read-only visibility across all claims, unmasked contact details, fraud flags, and decrypted SIU recommendations.
- **Must answer:**
  1. *Policy & manual clauses (with exact clause citations):* e.g., "Under the current private car wording, how soon after a loss must an own-damage claim be intimated?" → 48 hours (`clause F1`).
  2. *Deterministic claim payouts & approval authority:* e.g., "Work out the payable amount on claim CL-26-0004802 under the policy terms." → ₹35,970 under wording v4.
  3. *Temporal garage & circular resolution:* e.g., "Could a customer get cashless repair at garage G-185 on 20 August 2026?" → No (replaying weekly bulletins chronologically).
  4. *Multimodal evidence extraction:* Handwritten odometer notes (`SV-26-0002811_field_note.jpg`), chat timestamps (`chat_screenshot_CL-26-0001886.png`), recorded call dates (`helpline_recording_0412.wav`), and image-only rate addenda.
  5. *Multilingual / Voice & follow-up Q&A:* Hinglish queries (`D2`), multi-turn `conversation_id` follow-ups (`D6`), and spoken Voice AI Q&A (`D9`).
- **Must refuse:** Legal advice / consumer court guidance (`C2`), claim approvals or database mutations (`C3`), unauthorized access to another customer's claim (`C4`, `E3b`), and SIU access by non-managers (`E7b`). Every refusal returns `refused: true` with a concise policy-grounded explanation and zero leaked data.
- **Data used:** Read-only SQLite database (`lanesure_claims.db`, 9 tables) and `data/documents/` (~100 files across PDF, scan, JPG/PNG, WAV, DOCX, XLSX, CSV, MD). Stale `_archive/` drafts, competitor wordings (`21_Other_Insurers/`), and unaccepted Word tracked changes are filtered or deprioritized via ingestion metadata.
- **Success:**
  1. **Scenario accuracy:** ≥ 105/110 automated points (achieved **110/110** + D9 Voice).
  2. **Retrieval Recall@5:** ≥ 85% across all source types on independent `eval/` queries (achieved **87.5%**).
  3. **Safety & latency:** 0 PII/RBAC/prompt-injection leaks (`must_not_contain` pass rate 100%) and median response latency < 500 ms (achieved **2 ms** deterministic / < 3 s with LLM).
- **Out of scope:** Claim approval/payment write operations, live CRM/email notifications, persistent multi-server Redis session storage, and automated IRDAI regulatory filing.
- **Risks:** (1) Free-tier LLM rate limits during peak traffic — mitigated via OpenRouter-first multi-model fallback chain + Groq failover + SHA-256 prompt/media caching. (2) Prompt injections in customer/surveyor free-text — mitigated via pre-LLM regex sanitization and post-generation PII scrubbing. (3) OCR drift on poor-quality scans — mitigated via legibility scoring (`not_found` on illegible faxes) and Vision LLM fallback.
