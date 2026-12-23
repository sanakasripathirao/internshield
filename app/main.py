"""InternShield API: live ingestion, ML scoring, dashboard and manual checks."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import settings
from .copilot import build_copilot
from .db import Database, utcnow
from .ingest import Ingestor
from .ml.detect import Detector
from .ml.risk import POLICY_VERSION
from .security import UnsafeURLError, fetch_page_text

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"

db = Database(settings.db_path)
detector = Detector(settings.artifacts_dir)
ingestor = Ingestor(db, detector, settings)
copilot = build_copilot(detector, settings)
_copilot_lock = asyncio.Lock()
_background: set[asyncio.Task] = set()


def _track(coro) -> None:
    task = asyncio.create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from .providers import build_providers

    db.ensure_sources({p.name: p.configured() for p in build_providers(settings)})
    if settings.scheduler_enabled:
        _track(ingestor.scheduler())
    if settings.startup_sync:
        _track(ingestor.sync("startup"))
    yield
    for task in list(_background):
        task.cancel()


app = FastAPI(title="InternShield", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_ready": detector.ready,
        "model_version": detector.model_version,
        "policy_version": POLICY_VERSION,
        "time": utcnow(),
    }


@app.get("/health", include_in_schema=False)
async def health_alias():
    return await health()


@app.get("/api/model")
async def model_card():
    metrics = detector.metrics or {}
    return {
        "ready": detector.ready,
        "model_version": detector.model_version,
        "threshold": detector.threshold,
        "policy_version": POLICY_VERSION,
        "metrics": metrics,
        "note": (
            "Trained on EMSCAD (2012-2014, fraud-enriched). Scores are a screening "
            "signal, not proof, and are not calibrated to this live feed."
        ),
    }


@app.get("/api/sources")
async def sources():
    return {"sources": db.get_sources(), "time": utcnow()}


@app.get("/api/stats")
async def stats():
    return {"stats": db.stats(stale_minutes=max(settings.sync_interval_minutes * 2, 30)), "time": utcnow()}


@app.get("/api/listings")
async def listings(
    status: str = Query("active", pattern="^(active|removed|all)$"),
    risk: str | None = Query(None, pattern="^(low|medium|high)$"),
    source: str | None = None,
    q: str | None = Query(None, max_length=120),
    sort: str = Query("newest", pattern="^(newest|updated|risk)$"),
    limit: int = Query(40, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    if status == "all":
        rows = []
        for s in ("active", "removed"):
            rows.extend(db.get_listings(s, risk, source, q, sort, limit, offset))
        return {"items": sorted(rows, key=lambda r: r["first_seen"], reverse=True)[:limit]}
    return {"items": db.get_listings(status, risk, source, q, sort, limit, offset)}


@app.get("/api/listings/{listing_id}")
async def listing_detail(listing_id: int):
    row = db.get_listing(listing_id)
    if not row:
        raise HTTPException(404, "Listing not found")
    return row


@app.get("/api/predictions")
async def predictions(limit: int = Query(20, ge=1, le=100)):
    return {"items": db.get_predictions(limit), "time": utcnow()}


@app.get("/api/dashboard")
async def dashboard():
    stats_payload = db.stats(stale_minutes=max(settings.sync_interval_minutes * 2, 30))
    return {
        "time": utcnow(),
        "stats": stats_payload,
        "sources": db.get_sources(),
        "listings": db.get_listings(limit=24),
        "predictions": db.get_predictions(8),
        "config": {
            "sync_interval_minutes": settings.sync_interval_minutes,
            "manual_cooldown_seconds": settings.manual_cooldown_seconds,
        },
        "model": {
            "ready": detector.ready,
            "model_version": detector.model_version,
            "holdout": (detector.metrics or {}).get("holdout"),
        },
        "disclaimer": (
            "Listings are published by employer job boards and are not verified by "
            "InternShield. A risk score is a screening signal, not an accusation."
        ),
    }


@app.get("/api/sync/status")
async def sync_status():
    return {
        "running": ingestor.lock.locked(),
        "scheduler_enabled": settings.scheduler_enabled,
        "interval_minutes": settings.sync_interval_minutes,
        "last_sync": db.stats(stale_minutes=max(settings.sync_interval_minutes * 2, 30)).get("last_sync"),
        "time": utcnow(),
    }


@app.post("/api/sync")
async def manual_sync():
    now = time.monotonic()
    if ingestor.lock.locked():
        return JSONResponse(status_code=409, content={"detail": "A sync is already running."})
    remaining = settings.manual_cooldown_seconds - (now - ingestor.last_manual)
    if ingestor.last_manual and remaining > 0:
        return JSONResponse(
            status_code=429,
            content={"detail": f"Please wait {int(remaining)}s before refreshing again."},
        )
    ingestor.last_manual = now
    _track(ingestor.sync("manual"))
    return {"status": "started", "time": utcnow()}


@app.get("/api/copilot/status")
async def copilot_status():
    return {"copilot": copilot.status(), "time": utcnow()}


class CopilotIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    text: str | None = Field(None, max_length=20000)
    listing_id: int | None = Field(None, ge=1)


@app.post("/api/copilot")
async def copilot_ask(payload: CopilotIn):
    """Ask the Safety Copilot about a pasted message or a live listing.

    Neither the question nor the pasted text is stored by this endpoint.
    CPU-heavy retrieval and an optional local LLM run in a worker thread,
    serialized so one model instance never serves two generations at once.
    """
    question = payload.question.strip()
    if len(question) < 3:
        raise HTTPException(422, "Ask a question with at least 3 characters.")
    text = (payload.text or "").strip()
    if text and payload.listing_id is not None:
        raise HTTPException(422, "Provide text or listing_id, not both.")
    if text and len(text) < 20:
        raise HTTPException(422, "Paste at least 20 characters of the listing or message.")

    title = None
    company = None
    source = "question"
    listing_text: str | None = None
    if payload.listing_id is not None:
        row = db.get_listing(payload.listing_id)
        if not row:
            raise HTTPException(404, "Listing not found")
        listing_text = row["description"]
        title = row.get("title")
        company = row.get("company")
        source = f"listing:{payload.listing_id}"
    elif text:
        listing_text = text
        source = "text"

    async with _copilot_lock:
        try:
            result = await asyncio.to_thread(
                copilot.run,
                question,
                text=listing_text,
                listing_title=title,
                listing_company=company,
                source=source,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - never leak internals
            raise HTTPException(500, f"Copilot failed ({type(exc).__name__}).") from exc
    return result


class AnalyzeIn(BaseModel):
    text: str | None = Field(None, max_length=20000)
    url: str | None = Field(None, max_length=2000)


@app.post("/api/analyze")
async def analyze(payload: AnalyzeIn):
    text = (payload.text or "").strip()
    url = (payload.url or "").strip()
    if bool(text) == bool(url):
        raise HTTPException(422, "Provide exactly one of text or url.")
    if text and len(text) < 20:
        raise HTTPException(422, "Paste at least 20 characters of the message or description.")

    host = None
    fetched_url = None
    if url:
        try:
            text, fetched_url = await fetch_page_text(url)
            host = fetched_url.split("/")[2].lower()
        except UnsafeURLError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - network failure is user-facing
            raise HTTPException(502, f"Could not fetch that link ({type(exc).__name__}).") from exc
        if len(text) < 300:
            raise HTTPException(
                422,
                "That page returned only "
                f"{len(text)} characters of text — it is probably rendered by JavaScript. "
                "Paste the job description instead so the score is based on real content.",
            )

    analysis = detector.analyze(text)
    digest = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
    db.record_investigation("url" if url else "text", digest, host, analysis)
    return {
        "assessment": analysis,
        "fetched_url": fetched_url,
        "kind": "url" if url else "text",
        "chars_analyzed": len(text),
        "time": utcnow(),
    }


@app.exception_handler(UnsafeURLError)
async def unsafe_url_handler(request: Request, exc: UnsafeURLError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})

