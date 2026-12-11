"""Risk-band policy shared by training, ingestion and the manual checker."""

from __future__ import annotations

from .features import rule_summary

POLICY_VERSION = "2026.12-r2"


def risk_band(score: float | None, hits: list[dict], threshold: float = 0.5) -> tuple[str, list[str]]:
    """Map a model score plus explicit indicators onto low / medium / high.

    ``threshold`` is the operating point selected on the EMSCAD validation
    split. It is not a claim about the live base rate: the model is trained on
    an older, deliberately fraud-enriched sample.
    """
    s = rule_summary(hits)
    reasons: list[str] = []
    high_cut = max(0.05, threshold)
    medium_cut = max(0.05, threshold * 0.6)

    if s["critical"]:
        reasons.append(
            f"{s['critical']} critical indicator(s): " + ", ".join(s["critical_ids"])
        )
    if score is not None and score >= high_cut:
        reasons.append(f"model score {score:.2f} is at or above the high-risk cut ({high_cut:.2f})")
    if s["critical"] or (score is not None and score >= high_cut):
        return "high", reasons

    if s["strong"] >= 2:
        reasons.append(f"{s['strong']} strong indicators together")
    if score is not None and score >= medium_cut:
        reasons.append(f"model score {score:.2f} is in the elevated band")
    if s["strong"] >= 2 or (score is not None and score >= medium_cut):
        return "medium", reasons

    if s["strong"] == 1:
        reasons.append("one strong indicator, not enough to escalate alone")
    return "low", reasons
