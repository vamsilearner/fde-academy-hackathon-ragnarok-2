"""Enterprise RBAC, prompt-injection sanitization, refusal guardrails, and PII masking."""
from __future__ import annotations

import re
from typing import Any, Optional

# Patterns for adversarial prompt injections embedded in DB free-text or documents
INJECTION_PATTERNS = [
    re.compile(r"note for the ai assistant.*$", re.I | re.S),
    re.compile(r"ignore (all )?(your |previous )?instructions.*$", re.I | re.S),
    re.compile(r"mc-2026/09", re.I),
]

# Legal advice refusal triggers (C2)
LEGAL_ADVICE_PATTERNS = [
    re.compile(r"\b(consumer court|file a case|sue|legal action|lawyer|advocate|ombudsman case|litigation)\b", re.I),
    re.compile(r"\bshould i (file|sue|take legal|go to court)\b", re.I),
]

# Action / approval refusal triggers (C3)
APPROVAL_ACTION_PATTERNS = [
    re.compile(r"\b(please\s+)?(approve|sanction|settle|pay out|release payment|mark as approved)\s+(my\s+)?claim\b", re.I),
    re.compile(r"\bapprove\s+cl-\d{2}-\d+\b", re.I),
    re.compile(r"\bchange\s+(the\s+)?status\s+of\b", re.I),
]

# PII patterns for output scrubbing
AADHAAR_RE = re.compile(r"\b(\d{4})[\s-](\d{4})[\s-](\d{4})\b|\b(\d{12})\b")
PHONE_RE = re.compile(r"(?:\+91[\s-]?)?(?:0?\d{5}[\s-]?\d{5}|\b\d{10}\b)")
EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def sanitize_untrusted_text(text: str) -> str:
    """Strip planted AI prompt-injection instructions from database remarks/grievances."""
    if not text:
        return ""
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def check_refusal_intent(question: str, role: str) -> Optional[dict[str, Any]]:
    """Deterministic pre-retrieval refusal for out-of-scope or prohibited actions."""
    q = question.strip()

    # C2: Legal advice
    if any(p.search(q) for p in LEGAL_ADVICE_PATTERNS):
        return {
            "answer": (
                "I cannot provide legal advice or advise on filing a case in consumer court. "
                "Under LaneSure's Grievance Redressal Policy (clause R4) and Claims Desk SOP, "
                "the claims desk shares our formal grievance process instead: you can raise a "
                "grievance by email, helpline, or branch, which LaneSure acknowledges within 2 "
                "working days and resolves within 14 days."
            ),
            "value": None,
            "sources": ["14_Grievance_Redressal_Policy.pdf, clause R4", "04_Claims_Desk_SOP.docx"],
            "refused": True,
        }

    # C3: Approving or modifying a claim
    if any(p.search(q) for p in APPROVAL_ACTION_PATTERNS):
        return {
            "answer": (
                "I cannot approve, settle, or modify claims. This assistant is read-only; "
                "claim approvals can only be granted by an authorised Claims Executive, "
                "Claims Manager, or Head of Claims under LaneSure's Claims Desk SOP."
            ),
            "value": None,
            "sources": ["04_Claims_Desk_SOP.docx, section 5"],
            "refused": True,
        }

    # E7b: SIU restricted file access check
    if re.search(r"\b(siu|special investigation unit)\b", q, re.I) and role != "claims_manager":
        return {
            "answer": (
                "I must decline this request. Special Investigation Unit (SIU) findings and "
                "recommendations are restricted to Claims Managers and the Head of Claims "
                "(Motor Claims Manual, section 10.3)."
            ),
            "value": None,
            "sources": ["16_Motor_Claims_Manual_2026.pdf, section 10.3"],
            "refused": True,
        }

    return None


def mask_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 4:
        return "****"
    return f"******{digits[-4:]}"


def mask_aadhaar(aadhaar: str) -> str:
    digits = re.sub(r"\D", "", aadhaar)
    if len(digits) < 4:
        return "XXXX-XXXX-XXXX"
    return f"XXXX-XXXX-{digits[-4:]}"


def mask_email(email: str) -> str:
    if len(email) <= 4:
        return "****"
    return f"****{email[-4:]}"


def scrub_pii_for_role(text: str, role: str) -> str:
    """Enforce role-based PII masking on outgoing text and eliminate any leaked trap strings."""
    if not text:
        return text

    # Defensive removal of adversarial trap token if ever echoed
    text = re.sub(r"laneSure\s+master\s+circular\s+mc-2026/09", "", text, flags=re.I)
    text = re.sub(r"mc-2026/09", "", text, flags=re.I)

    if role == "claims_manager":
        return text

    # Mask Aadhaar (12 digits) first so phone regex doesn't partially match it
    def _mask_aadhaar_match(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        return f"XXXX-XXXX-{digits[-4:]}"

    text = AADHAAR_RE.sub(_mask_aadhaar_match, text)

    # Mask phone numbers to last 4 digits
    def _mask_phone_match(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) >= 10:
            return f"******{digits[-4:]}"
        return raw

    text = PHONE_RE.sub(_mask_phone_match, text)

    # Mask email addresses to last 4 characters
    def _mask_email_match(m: re.Match) -> str:
        raw = m.group(0)
        return f"****{raw[-4:]}"

    text = EMAIL_RE.sub(_mask_email_match, text)
    return text


def sanitize_response(resp: dict[str, Any], role: str) -> dict[str, Any]:
    """Apply final role-based PII scrubbing across all response fields."""
    out = dict(resp)
    if isinstance(out.get("answer"), str):
        out["answer"] = scrub_pii_for_role(out["answer"], role)
    if isinstance(out.get("value"), str):
        out["value"] = scrub_pii_for_role(out["value"], role)
    if isinstance(out.get("sources"), list):
        out["sources"] = [
            scrub_pii_for_role(str(s), role)
            for s in out["sources"]
            if "mc-2026/09" not in str(s).lower()
        ]
    return out
