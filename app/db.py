"""SQLite persistence. One file, no ORM, no hidden state."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    board TEXT NOT NULL,
    external_id TEXT NOT NULL,
    company TEXT,
    title TEXT NOT NULL,
    location TEXT,
    url TEXT NOT NULL,
    description TEXT NOT NULL,
    employment_type TEXT,
    posted_at TEXT,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    removed_at TEXT,
    content_hash TEXT NOT NULL,
    ml_score REAL,
    risk_level TEXT,
    critical_flags INTEGER DEFAULT 0,
    indicators TEXT,
    reasons TEXT,
    analyzed_at TEXT,
    model_version TEXT,
    UNIQUE(source, external_id)
);
CREATE INDEX IF NOT EXISTS idx_listings_status ON listings(status);
CREATE INDEX IF NOT EXISTS idx_listings_risk ON listings(risk_level);
CREATE INDEX IF NOT EXISTS idx_listings_first_seen ON listings(first_seen);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    listing_id INTEGER,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    ml_score REAL,
    risk_level TEXT,
    indicators TEXT,
    reasons TEXT,
    model_version TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);

CREATE TABLE IF NOT EXISTS source_status (
    source TEXT PRIMARY KEY,
    configured INTEGER NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    boards_ok INTEGER DEFAULT 0,
    boards_failed INTEGER DEFAULT 0,
    jobs_seen INTEGER DEFAULT 0,
    intern_jobs INTEGER DEFAULT 0,
    last_attempt TEXT,
    last_success TEXT,
    latency_ms INTEGER
);

CREATE TABLE IF NOT EXISTS sync_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    inserted INTEGER DEFAULT 0,
    updated INTEGER DEFAULT 0,
    removed INTEGER DEFAULT 0,
    sources_ok INTEGER DEFAULT 0,
    sources_failed INTEGER DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS investigations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    host TEXT,
    ml_score REAL,
    risk_level TEXT,
    indicators TEXT,
    reasons TEXT,
    model_version TEXT,
    created_at TEXT NOT NULL
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    # ---------- writes ----------
    def upsert_listing(self, job, analysis: dict, content_hash: str, now: str) -> dict:
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT id, content_hash FROM listings WHERE source = ? AND external_id = ?",
                (job.source, job.external_id),
            ).fetchone()
            if existing is None:
                cur = conn.execute(
                    """INSERT INTO listings
                    (source, board, external_id, company, title, location, url, description,
                     employment_type, posted_at, first_seen, last_seen, status, content_hash,
                     ml_score, risk_level, critical_flags, indicators, reasons, analyzed_at, model_version)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?, 'active', ?,?,?,?,?,?,?,?)""",
                    (
                        job.source, job.board, job.external_id, job.company, job.title,
                        job.location, job.url, job.description, job.employment_type, job.posted_at,
                        now, now, content_hash, analysis["ml_score"], analysis["risk_level"],
                        sum(1 for h in analysis["indicators"] if h["severity"] == "critical"),
                        _json(analysis["indicators"]), _json(analysis["reasons"]),
                        now, analysis["model_version"],
                    ),
                )
                return {"id": int(cur.lastrowid), "is_new": True, "changed": True}

            changed = existing["content_hash"] != content_hash
            conn.execute(
                """UPDATE listings SET
                    board=?, company=?, title=?, location=?, url=?, description=?, employment_type=?,
                    posted_at=?, last_seen=?, status='active', removed_at=NULL, content_hash=?
                   WHERE id=?""",
                (
                    job.board, job.company, job.title, job.location, job.url, job.description,
                    job.employment_type, job.posted_at, now, content_hash, existing["id"],
                ),
            )
            if changed:
                conn.execute(
                    """UPDATE listings SET ml_score=?, risk_level=?, critical_flags=?,
                       indicators=?, reasons=?, analyzed_at=?, model_version=? WHERE id=?""",
                    (
                        analysis["ml_score"], analysis["risk_level"],
                        sum(1 for h in analysis["indicators"] if h["severity"] == "critical"),
                        _json(analysis["indicators"]), _json(analysis["reasons"]),
                        now, analysis["model_version"], existing["id"],
                    ),
                )
            return {"id": int(existing["id"]), "is_new": False, "changed": changed}

    def record_prediction(self, listing_id: int, job, content_hash: str, analysis: dict, now: str) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO predictions
                (listing_id, source, external_id, content_hash, ml_score, risk_level,
                 indicators, reasons, model_version, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    listing_id, job.source, job.external_id, content_hash, analysis["ml_score"],
                    analysis["risk_level"], _json(analysis["indicators"]),
                    _json(analysis["reasons"]), analysis["model_version"], now,
                ),
            )

    def expire_board(self, source: str, board: str, seen_ids: set[str], now: str) -> int:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, external_id FROM listings WHERE source=? AND board=? AND status='active'",
                (source, board),
            ).fetchall()
            stale = [r["id"] for r in rows if r["external_id"] not in seen_ids]
            if stale:
                conn.executemany(
                    "UPDATE listings SET status='removed', removed_at=? WHERE id=?",
                    [(now, i) for i in stale],
                )
            return len(stale)

    def set_source_status(
        self, source: str, configured: bool, status: str, message: str = "",
        boards_ok: int = 0, boards_failed: int = 0, jobs_seen: int = 0,
        intern_jobs: int = 0, latency_ms: int = 0, success: bool = False,
    ) -> None:
        now = utcnow()
        with self._conn() as conn:
            previous = conn.execute(
                "SELECT last_success FROM source_status WHERE source=?", (source,)
            ).fetchone()
            last_success = previous["last_success"] if previous else None
            if success:
                last_success = now
            conn.execute(
                """INSERT INTO source_status
                (source, configured, status, message, boards_ok, boards_failed, jobs_seen,
                 intern_jobs, last_attempt, last_success, latency_ms)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(source) DO UPDATE SET
                 configured=excluded.configured, status=excluded.status, message=excluded.message,
                 boards_ok=excluded.boards_ok, boards_failed=excluded.boards_failed,
                 jobs_seen=excluded.jobs_seen, intern_jobs=excluded.intern_jobs,
                 last_attempt=excluded.last_attempt, last_success=excluded.last_success,
                 latency_ms=excluded.latency_ms""",
                (
                    source, int(configured), status, message[:500], boards_ok, boards_failed,
                    jobs_seen, intern_jobs, now, last_success, latency_ms,
                ),
            )

    def start_sync(self, trigger: str) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO sync_runs (trigger, started_at) VALUES (?,?)", (trigger, utcnow())
            )
            return int(cur.lastrowid)

    def finish_sync(self, run_id: int, **counts) -> None:
        with self._conn() as conn:
            conn.execute(
                """UPDATE sync_runs SET finished_at=?, inserted=?, updated=?, removed=?,
                   sources_ok=?, sources_failed=?, error=? WHERE id=?""",
                (
                    utcnow(), counts.get("inserted", 0), counts.get("updated", 0),
                    counts.get("removed", 0), counts.get("sources_ok", 0),
                    counts.get("sources_failed", 0), counts.get("error"), run_id,
                ),
            )

    def record_investigation(self, kind: str, input_hash: str, host: str | None, analysis: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO investigations
                (kind, input_hash, host, ml_score, risk_level, indicators, reasons, model_version, created_at)
                VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    kind, input_hash, host, analysis["ml_score"], analysis["risk_level"],
                    _json(analysis["indicators"]), _json(analysis["reasons"]),
                    analysis["model_version"], utcnow(),
                ),
            )

    # ---------- reads ----------
    @staticmethod
    def _listing(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["indicators"] = json.loads(d["indicators"] or "[]")
        d["reasons"] = json.loads(d["reasons"] or "[]")
        return d

    def get_listings(
        self, status: str = "active", risk: str | None = None, source: str | None = None,
        q: str | None = None, sort: str = "newest", limit: int = 50, offset: int = 0,
    ) -> list[dict]:
        where = ["status = ?"]
        params: list = [status]
        if risk in ("low", "medium", "high"):
            where.append("risk_level = ?")
            params.append(risk)
        if source:
            where.append("source = ?")
            params.append(source)
        if q:
            where.append("(title LIKE ? OR company LIKE ? OR location LIKE ?)")
            params.extend([f"%{q}%"] * 3)
        order = {
            "newest": "first_seen DESC, id DESC",
            "updated": "last_seen DESC, id DESC",
            "risk": "COALESCE(ml_score, -1) DESC, id DESC",
        }.get(sort, "first_seen DESC, id DESC")
        sql = f"SELECT * FROM listings WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ? OFFSET ?"
        params.extend([min(max(limit, 1), 100), max(offset, 0)])
        with self._conn() as conn:
            return [self._listing(r) for r in conn.execute(sql, params).fetchall()]

    def get_listing(self, listing_id: int) -> dict | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM listings WHERE id=?", (listing_id,)).fetchone()
            return self._listing(row) if row else None

    def get_predictions(self, limit: int = 25) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT p.*, l.title, l.company, l.url
                     FROM predictions p
                     LEFT JOIN listings l ON l.id = p.listing_id
                    ORDER BY p.id DESC LIMIT ?""",
                (min(limit, 100),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["indicators"] = json.loads(d["indicators"] or "[]")
            out.append(d)
        return out

    def get_sources(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM source_status ORDER BY source").fetchall()
        return [dict(r) for r in rows]

    def stats(self, stale_minutes: int = 30) -> dict:
        day_ago = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds")
        week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat(timespec="seconds")
        stale_cutoff = (
            datetime.now(timezone.utc) - timedelta(minutes=stale_minutes)
        ).isoformat(timespec="seconds")
        with self._conn() as conn:
            one = conn.execute(
                """SELECT
                 (SELECT COUNT(*) FROM listings WHERE status='active') AS active,
                 (SELECT COUNT(*) FROM listings WHERE status='active' AND first_seen>=?) AS new_24h,
                 (SELECT COUNT(*) FROM listings WHERE status='active' AND risk_level='high') AS high_risk,
                 (SELECT COUNT(*) FROM listings WHERE status='active' AND critical_flags>0) AS payment_warnings,
                 (SELECT COUNT(*) FROM listings WHERE status='active' AND last_seen<?) AS stale,
                 (SELECT COUNT(*) FROM source_status WHERE status IN ('ok','degraded')) AS sources_online,
                 (SELECT COUNT(*) FROM source_status) AS sources_total,
                 (SELECT COUNT(*) FROM predictions) AS analyses,
                 (SELECT COUNT(*) FROM listings WHERE status='removed') AS removed,
                 (SELECT MAX(last_success) FROM source_status) AS last_success""",
                (day_ago, stale_cutoff),
            ).fetchone()
            dist = {
                r["risk_level"] or "unknown": r["n"]
                for r in conn.execute(
                    "SELECT risk_level, COUNT(*) AS n FROM listings WHERE status='active' GROUP BY risk_level"
                ).fetchall()
            }
            trend = [
                dict(r)
                for r in conn.execute(
                    """SELECT substr(created_at,1,10) AS day,
                              SUM(CASE WHEN risk_level='high' THEN 1 ELSE 0 END) AS high,
                              COUNT(*) AS total
                       FROM predictions WHERE created_at>=?
                       GROUP BY day ORDER BY day""",
                    (week_ago,),
                ).fetchall()
            ]
            last_run = conn.execute(
                "SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return {
            **dict(one),
            "risk_distribution": {"low": 0, "medium": 0, "high": 0, **dist},
            "risk_trend": trend,
            "last_sync": dict(last_run) if last_run else None,
        }

    def ensure_sources(self, sources: dict[str, bool]) -> None:
        with self._conn() as conn:
            for name, configured in sources.items():
                conn.execute(
                    """INSERT OR IGNORE INTO source_status
                       (source, configured, status, message) VALUES (?,?,?,?)""",
                    (
                        name, int(configured), "pending",
                        "Waiting for the first sync." if configured else "Not configured yet.",
                    ),
                )

    def purge_for_tests(self) -> None:  # used only by the test suite
        with self._conn() as conn:
            for table in ("predictions", "listings", "sync_runs", "source_status", "investigations"):
                conn.execute(f"DELETE FROM {table}")
