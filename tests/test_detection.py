import hashlib
from pathlib import Path

import pytest

from app.ml.features import extract_flags, rule_summary
from app.ml.risk import risk_band
from app.security import UnsafeURLError, is_blocked_ip, validate_public_url


def test_paid_internship_is_not_a_fee():
    hits = extract_flags("This is a paid internship with a monthly stipend.")
    assert rule_summary(hits)["critical"] == 0


def test_registration_fee_is_critical():
    hits = extract_flags("Pay the registration fee within 24 hours to confirm your seat.")
    summary = rule_summary(hits)
    assert summary["critical"] >= 1
    assert "upfront_fee" in summary["critical_ids"]


def test_security_deposit_is_critical():
    hits = extract_flags("A refundable security deposit of 2000 is required for onboarding.")
    assert "security_deposit" in rule_summary(hits)["critical_ids"]


def test_free_email_is_strong_not_critical():
    hits = extract_flags("Send your CV to hr.internships@gmail.com")
    summary = rule_summary(hits)
    assert summary["critical"] == 0
    assert any(h["id"] == "personal_email" and h["severity"] == "strong" for h in hits)


def test_band_escalates_on_critical_indicator_even_with_low_score():
    hits = extract_flags("Pay a training fee of 1500 before joining.")
    level, reasons = risk_band(0.01, hits, threshold=0.27)
    assert level == "high"
    assert reasons


def test_band_uses_model_threshold():
    assert risk_band(0.30, [], threshold=0.27)[0] == "high"
    assert risk_band(0.10, [], threshold=0.27)[0] == "low"


def test_negated_fee_boilerplate_is_not_flagged():
    hits = extract_flags(
        "Our recruiters will never ask you to pay a fee, send money, deposit or cash a "
        "check, or share your Social Security number or bank account details."
    )
    assert rule_summary(hits)["critical"] == 0


def test_crypto_department_name_is_not_a_payment_flag():
    hits = extract_flags("You will work with our Crypto, Financial Crimes and Credit teams.")
    assert not any(h["id"] == "payment_instrument" for h in hits)


def test_actual_crypto_payment_is_flagged():
    hits = extract_flags("Send the registration fee via bitcoin wallet to confirm your seat.")
    assert any(h["id"] == "payment_instrument" for h in hits)


def test_nat64_public_addresses_are_allowed():
    # 64:ff9b::/96 wraps 108.158.251.20, a public address.
    assert not is_blocked_ip("64:ff9b::6c9e:fb14")


def test_nat64_and_6to4_private_addresses_are_blocked():
    assert is_blocked_ip("64:ff9b::7f00:1")      # 127.0.0.1 via NAT64
    assert is_blocked_ip("2002:7f00:1::")        # 127.0.0.1 via 6to4


def test_private_targets_are_rejected():
    for url in (
        "http://127.0.0.1/admin",
        "http://localhost:80/",
        "http://10.0.0.5/",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "http://example.com:8080/",
        "http://user:pass@example.com/",
    ):
        with pytest.raises(UnsafeURLError):
            validate_public_url(url)


def test_clean_html_strips_scripts():
    from app.providers import clean_html

    text = clean_html("<p>Hello <script>alert(1)</script><b>world</b></p>")
    assert "Hello" in text and "world" in text
    assert "alert" not in text
    assert "<b>" not in text
