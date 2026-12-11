from types import SimpleNamespace

from app.db import Database


def job(external_id="1", title="Data Intern", board="acme"):
    return SimpleNamespace(
        source="greenhouse", board=board, external_id=external_id, company="acme",
        title=title, location="Remote", url=f"https://example.com/{external_id}",
        description="A real description", employment_type="", posted_at="",
    )


def analysis(score=0.1, level="low"):
    return {
        "ml_score": score, "risk_level": level, "indicators": [], "reasons": [],
        "model_version": "test",
    }


def test_upsert_is_idempotent_and_detects_changes(tmp_path):
    db = Database(tmp_path / "test.db")
    now = "2026-12-11T00:00:00+00:00"

    saved = db.upsert_listing(job(), analysis(), "hash-1", now)
    assert saved["is_new"] and saved["changed"]

    again = db.upsert_listing(job(), analysis(), "hash-1", now)
    assert not again["is_new"] and not again["changed"]

    changed = db.upsert_listing(job(title="Data Intern II"), analysis(), "hash-2", now)
    assert changed["changed"]

    assert db.stats()["active"] == 1


def test_expiry_marks_only_missing_listings(tmp_path):
    db = Database(tmp_path / "test.db")
    now = "2026-12-11T00:00:00+00:00"
    db.upsert_listing(job("1"), analysis(), "h1", now)
    db.upsert_listing(job("2"), analysis(), "h2", now)

    removed = db.expire_board("greenhouse", "acme", {"1"}, now)
    assert removed == 1
    active = db.get_listings()
    assert [r["external_id"] for r in active] == ["1"]

    # A listing that reappears is reactivated rather than duplicated.
    db.upsert_listing(job("2"), analysis(), "h2", now)
    assert db.stats()["active"] == 2


def test_high_risk_filter_and_stats(tmp_path):
    db = Database(tmp_path / "test.db")
    now = "2026-12-11T00:00:00+00:00"
    db.upsert_listing(job("1"), analysis(0.91, "high"), "h1", now)
    db.upsert_listing(job("2"), analysis(0.02, "low"), "h2", now)

    high = db.get_listings(risk="high")
    assert len(high) == 1
    assert db.stats()["high_risk"] == 1
