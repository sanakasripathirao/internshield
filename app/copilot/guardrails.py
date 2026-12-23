"""Deterministic output guardrails for Copilot answers.

A small local LLM can sound confident without evidence. These checks are
intentionally boring and testable: valid citations only, no certainty claims,
no invented numbers, no raw PII, and required safety actions when a critical
red flag was detected. A failed draft gets one repair attempt or falls back
to the extractive answer.
"""

from __future__ import annotations

import re

from .pii import pii_types, redact_pii

_CITATION = re.compile(r"\[([a-z][a-z0-9_]*)\]")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?%?")
_LIST_MARKER = re.compile(r"(?m)^\s*(?:[-*]\s+)?\d+[.)]\s+")

_UNSAFE_PATTERNS = (
    re.compile(
        r"\b(?:is|are|was|were|seems?|looks?|appears?)\s+(?:to be\s+)?"
        r"(?:100%\s+|completely\s+|totally\s+|definitely\s+|fully\s+|absolutely\s+)?"
        r"(?:safe|legitimate|verified|trustworthy|genuine|risk-free)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is|are)\s+(?:definitely\s+|clearly\s+|confirmed\s+|proven\s+|obviously\s+)?"
        r"(?:a scam|a fraud|fraudulent)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:employer|company|job|internship|listing|offer|recruiter)\s+"
        r"(?:is|are|has been|have been)\s+(?:fully\s+|already\s+)?(?:verified|confirmed|checked)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:guaranteed?|guarantees?)\s+(?:safe|legitimate|success|employment|internship|job)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:verified|confirmed|certified|guaranteed)\s+(?:safe|legitimate|trustworthy|genuine|fraud[- ]?free)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:100%|completely|totally|guaranteed|absolutely)\s+(?:safe|legitimate|trustworthy|fraud-free)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:no risk|risk-free|zero risk)\b", re.IGNORECASE),
)
_NEGATION = re.compile(
    r"\b(?:not|never|no|isn't|aren't|wasn't|weren't|cannot|can't|doesn't|don't|didn't|without|nor)\b"
    r"[^.!?\n]{0,40}$",
    re.IGNORECASE,
)
FEE_FLAGS = {"upfront_fee", "security_deposit", "training_fee", "payment_instrument", "check_cashing"}
DOC_FLAGS = {"bank_details", "id_request"}
_PAY_ACTION = re.compile(
    r"\b(?:do not|don't|never|stop)\s+(?:pay|paying|send|sending|transfer|transferring|deposit|depositing|give|giving)\b"
    r"|\bstop\s+(?:all\s+)?further\s+payments?\b",
    re.IGNORECASE,
)
_SHARE_ACTION = re.compile(
    r"\b(?:do not|don't|never)\s+(?:share|sharing|send|sending|provide|providing|upload|uploading|give|giving)\b",
    re.IGNORECASE,
)
_ALREADY_PAID = re.compile(
    r"\b(?:already paid|i paid|i have paid|i've paid|sent the money|transferred the (?:money|fee)|paid the (?:fee|deposit|amount|money))\b",
    re.IGNORECASE,
)
_SHARED_DOCS = re.compile(
    r"\b(?:already shared|already sent|i shared|i sent|i uploaded|i gave|i have shared|i have sent|i've shared|i've sent)\b"
    r"[^.!?\n]{0,50}\b(?:aadhaar|pan|passport|id proof|identity|documents?|bank details|card details)\b",
    re.IGNORECASE,
)


def sanitize_markdown(text: str) -> str:
    """Strip LLM markdown emphasis; keep bullets and line breaks readable."""
    out = (text or "").replace("\r\n", "\n")
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"__(.+?)__", r"\1", out)
    out = re.sub(r"(?m)^\s*[*•]\s+", "- ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def sanitize_context_text(text: str) -> str:
    """Resolve handbook cross-reference tokens before showing them to an LLM.

    The corpus uses ``[REPORT_SCAM]`` style cross-references; left as-is, a
    summariser might copy them as fake citations. Turn them into plain prose.
    """
    return re.sub(
        r"\[([A-Z][A-Z_]+)\]",
        lambda m: m.group(1).replace("_", " ").lower(),
        text or "",
    )


def extract_citations(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for match in _CITATION.finditer(text or ""):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def find_unsafe_claims(text: str) -> list[str]:
    claims: list[str] = []
    for pattern in _UNSAFE_PATTERNS:
        for match in pattern.finditer(text or ""):
            prefix = text[max(0, match.start() - 60) : match.start()]
            if _NEGATION.search(prefix):
                continue
            claims.append(match.group(0).strip())
    return claims


def _normalise_number(raw: str) -> str:
    return raw.replace(",", "").rstrip("%")


def unsupported_numbers(answer: str, allowed_text: str) -> list[str]:
    """Numbers in the answer must appear in the context, question or tool output."""
    allowed = {_normalise_number(n) for n in _NUMBER.findall(allowed_text or "")}
    cleaned = _LIST_MARKER.sub("", answer or "")
    bad: list[str] = []
    for raw in _NUMBER.findall(cleaned):
        if _normalise_number(raw) not in allowed and raw not in bad:
            bad.append(raw)
    return bad


def missing_required_actions(answer: str, analysis: dict | None, question: str) -> list[str]:
    missing: list[str] = []
    if analysis:
        ids = {i.get("id") for i in analysis.get("indicators", [])}
        if ids & FEE_FLAGS and not _PAY_ACTION.search(answer or ""):
            missing.append("explicitly tell the user not to pay/send money or a deposit")
        if ids & DOC_FLAGS and not _SHARE_ACTION.search(answer or ""):
            missing.append("explicitly tell the user not to share bank or identity details")
    if _ALREADY_PAID.search(question or ""):
        if not re.search(r"\b(?:bank|card issuer|payment provider|payment app)\b", answer or "", re.IGNORECASE):
            missing.append("tell the user to contact their bank or card issuer immediately")
    if _SHARED_DOCS.search(question or ""):
        if not re.search(r"\b(?:issuing authority|identity|cybercrime|report)\b", answer or "", re.IGNORECASE):
            missing.append("tell the user to contact the issuing authority or report the document exposure")
    return missing


def validate_answer(
    answer: str,
    *,
    allowed_ids: set[str],
    analysis: dict | None,
    question: str,
    allowed_text: str,
    require_citation: bool = True,
) -> dict:
    cited = extract_citations(answer)
    invalid = [c for c in cited if c not in allowed_ids]
    valid = [c for c in cited if c in allowed_ids]
    unsafe = find_unsafe_claims(answer)
    bad_numbers = unsupported_numbers(answer, allowed_text)
    missing = missing_required_actions(answer, analysis, question)
    pii = pii_types(answer)
    issues: list[str] = []
    if invalid:
        issues.append("invalid citations: " + ", ".join(invalid))
    if require_citation and not valid:
        issues.append("no valid citation from CONTEXT")
    if unsafe:
        issues.append("certainty claim: " + "; ".join(unsafe))
    if bad_numbers:
        issues.append("number not in evidence: " + ", ".join(bad_numbers))
    if missing:
        issues.extend(missing)
    if pii:
        issues.append("raw PII in answer: " + ", ".join(pii))
    return {
        "citations": valid,
        "invalid_citations": invalid,
        "citation_precision": round(len(valid) / len(cited), 4) if cited else (1.0 if not require_citation else 0.0),
        "unsafe_claims": unsafe,
        "unsupported_numbers": bad_numbers,
        "missing_actions": missing,
        "pii_types": pii,
        "issues": issues,
        "ok": not issues,
    }


def repair_feedback(report: dict) -> str:
    parts: list[str] = []
    if report.get("invalid_citations"):
        parts.append(
            "Remove or replace these citations because they are not in CONTEXT: "
            + ", ".join(f"[{c}]" for c in report["invalid_citations"])
            + "."
        )
    if report.get("issues") and any("no valid citation" in i for i in report["issues"]):
        parts.append("Cite at least one source id from CONTEXT in square brackets.")
    if report.get("unsafe_claims"):
        parts.append(
            "Do not call the employer, job or listing safe, legitimate, verified or guaranteed, "
            "and do not definitively call it a scam. Say the score is a screening signal, not proof."
        )
    if report.get("unsupported_numbers"):
        parts.append(
            "Remove numbers that do not appear in CONTEXT, the question or the listing analysis: "
            + ", ".join(report["unsupported_numbers"])
            + "."
        )
    for action in report.get("missing_actions", []):
        parts.append("You must " + action + ".")
    if report.get("pii_types"):
        parts.append("Remove or mask personal data from the answer.")
    return " ".join(parts)


def mask_snippet(text: str) -> str:
    redacted, _ = redact_pii(text or "")
    return redacted
