"""Ingestion: fetch every configured source, analyse what is new or changed."""

from __future__ import annotations

import asyncio
import hashlib
import time
from datetime import datetime, timezone

import httpx

from .providers import build_providers

USER_AGENT = "InternShield/1.0 (+https://github.com/sanakasripathirao/internshield)"


def content_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update((part or "").encode("utf-8", "ignore"))
        h.update(b"\x1f")
    return h.hexdigest()


def _message(errors: list[str]) -> str:
    if not errors:
        return ""
    shown = errors[:3]
    suffix = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
    return "; ".join(shown) + suffix


class Ingestor:
    def __init__(self, db, detector, cfg):
        self.db = db
        self.detector = detector
        self.cfg = cfg
        self.lock = asyncio.Lock()
        self.last_manual = 0.0

    async def _timed_fetch(self, provider, client):
        started = time.perf_counter()
        try:
            result = await provider.fetch(client)
            return result, int((time.perf_counter() - started) * 1000), None
        except Exception as exc:  # noqa: BLE001 - source status is the UI
            return None, int((time.perf_counter() - started) * 1000), exc

    async def sync(self, trigger: str = "schedule") -> dict:
        if self.lock.locked():
            return {"status": "already_running"}
        async with self.lock:
            run_id = self.db.start_sync(trigger)
            providers = build_providers(self.cfg)
            inserted = updated = removed = 0
            ok = failed = 0
            fatal = []

            async with httpx.AsyncClient(
                timeout=35.0,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                limits=httpx.Limits(max_connections=16),
            ) as client:
                for provider in providers:
                    if not provider.configured():
                        self.db.set_source_status(
                            provider.name, False, "not_configured",
                            "No boards or API keys configured for this source.",
                        )
                        continue

                    result, latency, exc = await self._timed_fetch(provider, client)
                    if exc is not None or result is None:
                        failed += 1
                        msg = f"{type(exc).__name__}: {exc}" if exc else "unknown error"
                        fatal.append(f"{provider.name}: {msg}")
                        self.db.set_source_status(
                            provider.name, True, "error", msg, latency_ms=latency
                        )
                        continue

                    status = result.status
                    if status == "ok":
                        ok += 1
                    else:
                        failed += 1
                        fatal.append(f"{provider.name}: {_message(result.errors)}")

                    seen: dict[str, set[str]] = {}
                    prepared = []
                    for job in result.jobs:
                        digest = content_hash(job.title, job.description, job.url)
                        text = f"{job.title}\n{job.company}\n{job.location}\n{job.description}"
                        prepared.append((job, digest, text))

                    analyses = await asyncio.to_thread(
                        self.detector.analyze_many, [p[2] for p in prepared]
                    )

                    for (job, digest, _), analysis in zip(prepared, analyses):
                        save = self.db.upsert_listing(job, analysis, digest, datetime.now(timezone.utc).isoformat(timespec="seconds"))
                        if save["is_new"]:
                            inserted += 1
                        elif save["changed"]:
                            updated += 1
                        if save["is_new"] or save["changed"]:
                            self.db.record_prediction(save["id"], job, digest, analysis, datetime.now(timezone.utc).isoformat(timespec="seconds"))
                        seen.setdefault(job.board, set()).add(job.external_id)

                    if provider.supports_removal_detection:
                        for board in result.boards_ok:
                            removed += self.db.expire_board(
                                provider.name, board, seen.get(board, set()),
                                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            )

                    self.db.set_source_status(
                        provider.name, True, status, _message(result.errors),
                        boards_ok=len(result.boards_ok), boards_failed=len(result.boards_failed),
                        jobs_seen=result.jobs_seen, intern_jobs=len(result.jobs),
                        latency_ms=latency, success=status in ("ok", "degraded"),
                    )

            self.db.finish_sync(
                run_id, inserted=inserted, updated=updated, removed=removed,
                sources_ok=ok, sources_failed=failed, error=_message(fatal) or None,
            )
            return {
                "status": "completed",
                "inserted": inserted,
                "updated": updated,
                "removed": removed,
                "sources_ok": ok,
                "sources_failed": failed,
            }

    async def scheduler(self) -> None:
        interval = self.cfg.sync_interval_minutes * 60
        while True:
            await asyncio.sleep(interval)
            try:
                await self.sync("schedule")
            except Exception:  # noqa: BLE001 - the loop must survive one bad run
                await asyncio.sleep(30)
