"""Red-flag extraction and numeric features for job-posting risk.

Every feature here is computed from text that exists on a live listing. We
deliberately do NOT use EMSCAD-only columns such as ``has_company_logo`` or
``telecommuting``: a model that needs them cannot score a Greenhouse or Ashby
posting at inference time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass(frozen=True)
class RedFlag:
    id: str
    label: str
    severity: str  # critical | strong | weak
    pattern: str
    why: str


# Patterns are intentionally narrow. A false accusation is worse than a missed
# weak signal, and "paid internship" must never be read as "pay us a fee".
RED_FLAGS: tuple[RedFlag, ...] = (
    RedFlag(
        "upfront_fee", "Asks for an upfront payment", "critical",
        r"\b(registration|application|processing|joining|onboarding|placement|"
        r"verification|documentation|admin(?:istration)?)\s+(fee|fees|charge|charges|cost)\b"
        r"|\bpay\s+(?:us\s+)?(?:a\s+)?(?:fee|fees|charge|charges)\b"
        r"|\bfee\s+(?:is\s+)?(?:required|mandatory|compulsory)\b",
        "Legitimate employers do not charge a candidate to apply or join.",
    ),
    RedFlag(
        "security_deposit", "Requests a deposit or refundable amount", "critical",
        r"\b(security|refundable|caution)\s+deposit\b"
        r"|\bdeposit\s+(?:amount|money|of)\b",
        "A deposit is a payment to the employer and a classic recruitment scam.",
    ),
    RedFlag(
        "training_fee", "Charges for training or certification", "critical",
        r"\b(training|certification|course|material|kit)\s+(fee|fees|charge|charges|cost)\b"
        r"|\bpay\s+for\s+(?:the\s+)?(?:training|certification|course|kit)\b",
        "Employers fund required training; charging for it is a red flag.",
    ),
    RedFlag(
        "payment_instrument", "Mentions wire, crypto or gift-card payment", "critical",
        r"\b(pay|paid|payment|send|sent|transfer|deposit)\b[^.\n]{0,40}\b"
        r"(wire\s+transfer|western\s+union|moneygram|gift\s*card|bitcoin|usdt|binance)\b"
        r"|\b(gift\s*card|bitcoin|usdt)\s+(?:code|wallet|address)\b"
        r"|\bcrypto(?:currency)?\s+payment\b",
        "Irreversible payment channels are used because they cannot be reversed.",
    ),
    RedFlag(
        "bank_details", "Asks for bank, card or identity details", "critical",
        r"\b(bank\s+account\s+(?:details|number)|routing\s+number|credit\s+card\s+number|"
        r"card\s+details|cvv|social\s+security\s+number|ssn|aadhaar|aadhar|pan\s+card)\b",
        "Identity and banking details belong to payroll onboarding, not selection.",
    ),
    RedFlag(
        "check_cashing", "Mentions cashing or forwarding a cheque", "critical",
        r"\b(cash|deposit|forward|send)\s+(?:the\s+)?(?:cheque|check)\b"
        r"|\bcheque\s+(?:clearing|processing)\b",
        "Overpayment / cheque-forwarding fraud makes the candidate liable.",
    ),
    RedFlag(
        "messaging_only", "Recruits only via WhatsApp or Telegram", "strong",
        r"\b(whatsapp|telegram|signal\s+app)\b",
        "Scam recruiters move conversations to channels with no audit trail.",
    ),
    RedFlag(
        "personal_email", "Uses a free personal email address", "strong",
        r"\b[a-z0-9._%+-]+@(gmail|yahoo|hotmail|outlook|rediffmail|protonmail)\.[a-z.]{2,}\b",
        "Real employers usually write from a company domain.",
    ),
    RedFlag(
        "unrealistic_pay", "Promises unusually high pay for no experience", "strong",
        r"\b(no\s+experience|fresher|any\s+graduate)\b[^.]{0,80}\b"
        r"(?:earn|salary|income|pay)\b[^.]{0,40}\b(?:[0-9]{2,}|lakh|lpa)\b"
        r"|\bearn\s+(?:up\s+to\s+)?(?:rs\.?|inr|₹|\$)\s?[0-9]{4,}\s*(?:per|\/)\s*(?:day|week)\b",
        "Pay far above market for unskilled work funds the scam, not the job.",
    ),
    RedFlag(
        "urgency", "Uses artificial urgency or limited slots", "weak",
        r"\b(limited\s+(?:slots|seats|positions)|only\s+[0-9]+\s+(?:slots|seats)|"
        r"apply\s+(?:today|immediately)|immediate\s+joining|hurry)\b",
        "Urgency discourages the candidate from checking the employer.",
    ),
    RedFlag(
        "no_interview", "Offers a role without any interview", "strong",
        r"\b(no\s+interview|direct\s+joining|instant\s+(?:offer|joining)|"
        r"selected\s+without\s+interview)\b",
        "A hiring decision without assessment is not a hiring process.",
    ),
    RedFlag(
        "mlm", "Contains multi-level-marketing language", "strong",
        r"\b(downline|network\s+marketing|refer\s+[0-9]+\s+(?:people|members)|"
        r"recruit\s+[0-9]+\s+(?:people|members)|passive\s+income)\b",
        "Income that depends on recruiting others is not an internship.",
    ),
    RedFlag(
        "id_request", "Requests identity documents before an offer", "strong",
        r"\b(send|share|upload)\s+(?:your\s+)?(?:aadhaar|aadhar|pan|passport|"
        r"driving\s+licence|id\s+proof)\b",
        "Document collection before a signed offer enables identity theft.",
    ),
    RedFlag(
        "registration_link", "Pushes an unverified third-party registration link", "weak",
        r"\b(register|registration)\s+(?:here|now|at)\b[^.]{0,40}\b(?:bit\.ly|tinyurl|"
        r"forms\.gle|linktr\.ee|t\.co)\b",
        "Shortened forms hide where the data actually goes.",
    ),
)

FLAG_BY_ID = {f.id: f for f in RED_FLAGS}
CRITICAL_IDS = {f.id for f in RED_FLAGS if f.severity == "critical"}
STRONG_IDS = {f.id for f in RED_FLAGS if f.severity == "strong"}

_FLAG_RE = {
    f.id: re.compile(f.pattern, re.IGNORECASE | re.DOTALL) for f in RED_FLAGS
}

_FREE_EMAIL = re.compile(
    r"\b[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|rediffmail|protonmail)\.[a-z.]{2,}\b",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")
_PHONE = re.compile(r"(?:\+?\d[\d\s().-]{7,}\d)")


def _snippet(text: str, start: int, end: int, pad: int = 42) -> str:
    """Quote the match plus context, trimmed to whole words with ellipses."""
    a = max(0, start - pad)
    b = min(len(text), end + pad)
    frag = re.sub(r"\s+", " ", text[a:b]).strip()
    if a > 0 and " " in frag:
        frag = frag.split(" ", 1)[1]
    if b < len(text) and " " in frag:
        frag = frag.rsplit(" ", 1)[0]
    lead = "…" if a > 0 else ""
    tail = "…" if b < len(text) else ""
    return f"{lead}{frag.strip(' ,.;:-')}{tail}"


# Anti-fraud boilerplate is common on legitimate boards: "we will never ask you
# to pay a fee". Only explicit refusals are treated as negation. A generic "no"
# anywhere in the clause is deliberately NOT enough: scam ads say "no
# experience needed, pay the fee" in the same sentence.
_NEGATION_RE = re.compile(
    r"(?:\bnever\b|\bnot\b|n't\b|\bno\b|\bzero\b)\s+"
    r"(?:ask|asks|asked|charge|charges|charged|request|requests|requested|"
    r"require|requires|required|need|needs|expect|expects)\b"
    r"[^.!?;\n]{0,170}$"
    r"|\b(?:no|zero)\s*$"
    r"|\bwithout\s+(?:any\s+)?(?:registration|application|processing|joining|"
    r"onboarding|placement|verification|training|certification)?\s*fees?\b",
    re.IGNORECASE,
)


def _is_negated(text: str, start: int) -> bool:
    prefix = text[max(0, start - 240):start]
    return bool(_NEGATION_RE.search(prefix))


def extract_flags(text: str) -> list[dict]:
    """Return every matched red flag with the exact snippet that matched."""
    if not text:
        return []
    hits: list[dict] = []
    for flag in RED_FLAGS:
        m = _FLAG_RE[flag.id].search(text)
        if not m:
            continue
        if _is_negated(text, m.start()):
            continue
        hits.append(
            {
                "id": flag.id,
                "label": flag.label,
                "severity": flag.severity,
                "why": flag.why,
                "snippet": _snippet(text, m.start(), m.end()),
            }
        )
    return hits


def _count(pattern: re.Pattern, text: str, cap: int = 5) -> int:
    return min(len(pattern.findall(text)), cap)


class IndicatorFeatures(BaseEstimator, TransformerMixin):
    """Binary presence of each red flag; one column per flag."""

    def fit(self, X, y=None):
        return self

    def transform(self, X: Iterable[str]):
        rows = []
        for text in X:
            hits = {h["id"] for h in extract_flags(text or "")}
            rows.append([1.0 if f.id in hits else 0.0 for f in RED_FLAGS])
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float32))

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"flag::{f.id}" for f in RED_FLAGS], dtype=object)


class StructuralFeatures(BaseEstimator, TransformerMixin):
    """Formatting and contact signals that do not depend on vocabulary."""

    NAMES = (
        "len_chars", "len_words", "uppercase_ratio", "digit_ratio",
        "exclamations", "questions", "currency_mentions", "url_count",
        "free_email", "phone_like", "line_count",
    )

    def fit(self, X, y=None):
        return self

    def transform(self, X: Iterable[str]):
        rows = []
        for text in X:
            t = text or ""
            n = max(len(t), 1)
            words = t.split()
            rows.append(
                [
                    min(len(t), 20000) / 20000,
                    min(len(words), 3000) / 3000,
                    sum(ch.isupper() for ch in t) / n,
                    sum(ch.isdigit() for ch in t) / n,
                    min(t.count("!"), 20) / 20,
                    min(t.count("?"), 20) / 20,
                    min(len(re.findall(r"[$₹£€]", t)), 20) / 20,
                    min(_count(_URL, t), 10) / 10,
                    1.0 if _FREE_EMAIL.search(t) else 0.0,
                    min(_count(_PHONE, t), 10) / 10,
                    min(t.count("\n"), 200) / 200,
                ]
            )
        return sparse.csr_matrix(np.asarray(rows, dtype=np.float32))

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"struct::{n}" for n in self.NAMES], dtype=object)


def rule_summary(hits: list[dict]) -> dict:
    critical = [h for h in hits if h["severity"] == "critical"]
    strong = [h for h in hits if h["severity"] == "strong"]
    return {
        "critical": len(critical),
        "strong": len(strong),
        "total": len(hits),
        "critical_ids": [h["id"] for h in critical],
    }
