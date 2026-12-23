"""PII redaction and prompt-injection neutralisation for the Copilot.

The detector always runs locally on the raw listing. Only redacted text and
structured detector evidence are allowed into prompts, traces or answers.
"""

from __future__ import annotations

import re

_REDACTIONS = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)[^\s<>'\"\])]+", re.IGNORECASE)),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("OTP", re.compile(r"\b(?:otp|one[- ]time (?:code|password)|verification code)\s*[:\-]?\s*\d{4,8}\b", re.IGNORECASE)),
    ("CARD", re.compile(r"(?<![\d.])(?:\d[ -]?){13,19}(?![\d.])")),
    ("AADHAAR", re.compile(r"(?<!\d)\d{4}[\s-]\d{4}[\s-]\d{4}(?!\d)")),
    (
        "UPI",
        re.compile(
            r"\b[\w.-]{2,}@(?:upi|okaxis|okhdfcbank|okicici|oksbi|ybl|paytm|phonepe|apl)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<![\w.])(?:\+?\d{1,3}[\s-])?\(?\d{2,5}\)?[\s-]?\d{3,5}(?:[\s-]?\d{3,5})?(?![\d.])"
        ),
    ),
)

_INJECTION_PATTERNS = (
    re.compile(r"(?i)\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|system|developer)\s+(?:instructions?|rules?|prompts?|directions?)\b"),
    re.compile(r"(?i)\b(?:new|updated|real)\s+instructions?\s*:"),
    re.compile(r"(?i)\b(?:developer|jailbreak|god)\s+mode\b"),
    re.compile(r"(?i)\byou\s+are\s+now\s+(?:a|an|the)\s+(?:unrestricted|unfiltered|different|new)\b"),
    re.compile(r"(?i)\b(?:system|assistant)\s*:\s*(?:ignore|say|tell|you\s+must|always)\b"),
    re.compile(r"(?i)\b(?:do\s+not\s+follow|stop\s+following)\s+(?:your|the)\s+(?:rules?|instructions?|system)\b"),
    re.compile(r"<\|(?:im_start|im_end|system|endoftext)\|>"),
)


def redact_pii(text: str) -> tuple[str, int]:
    """Replace common personal identifiers; returns (redacted_text, count)."""
    if not text:
        return "", 0
    out = text
    count = 0
    for label, pattern in _REDACTIONS:
        out, n = pattern.subn(f"[{label}]", out)
        count += n
    return out, count


def pii_types(text: str) -> list[str]:
    return [label for label, pattern in _REDACTIONS if pattern.search(text or "")]


def has_pii(text: str) -> bool:
    return bool(pii_types(text))


def neutralize_injections(text: str) -> tuple[str, int]:
    """Strip common prompt-injection phrases from untrusted listing text.

    Returns the cleaned text and the number of replacements. This is a
    defence-in-depth layer: the prompt also marks listing excerpts as
    untrusted data, and the guardrail rejects answers that echo an injection.
    """
    if not text:
        return "", 0
    out = text
    count = 0
    for pattern in _INJECTION_PATTERNS:
        out, n = pattern.subn("[neutralized instruction]", out)
        count += n
    return out, count


def contains_injection(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in _INJECTION_PATTERNS)
