"""Provider adapters for public job-board APIs.

Each adapter returns only what the source actually published. No adapter
invents, enriches or "repairs" a listing. If a board is not configured the
adapter reports that instead of returning anything.
"""

from __future__ import annotations

import asyncio
import html
import re
from dataclasses import dataclass, field

import httpx

INTERN_RE = re.compile(
    r"\b(intern|interns|internship|internships|co-?op|placement\s+student|"
    r"industrial\s+trainee|summer\s+analyst|summer\s+associate)\b",
    re.IGNORECASE,
)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t\r\f\v]+")


def is_internship(title: str) -> bool:
    return bool(INTERN_RE.search(title or ""))


def clean_html(raw: str | None) -> str:
    """Strip tags. Provider HTML is sometimes escaped twice, so unescape twice."""
    if not raw:
        return ""
    text = html.unescape(html.unescape(raw))
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = TAG_RE.sub(" ", text)
    text = text.replace("\xa0", " ")
    lines = [WS_RE.sub(" ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)[:20000]


@dataclass
class Job:
    source: str
    board: str
    external_id: str
    company: str
    title: str
    location: str
    url: str
    description: str
    employment_type: str = ""
    posted_at: str = ""


@dataclass
class FetchResult:
    jobs: list[Job] = field(default_factory=list)
    boards_ok: list[str] = field(default_factory=list)
    boards_failed: list[str] = field(default_factory=list)
    jobs_seen: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.boards_ok and not self.boards_failed:
            return "ok"
        if self.boards_ok and self.boards_failed:
            return "degraded"
        return "error"


class Provider:
    name = "base"
    supports_removal_detection = True

    def configured(self) -> bool:
        raise NotImplementedError

    async def fetch(self, client: httpx.AsyncClient) -> FetchResult:
        raise NotImplementedError

    @staticmethod
    async def _get_json(client: httpx.AsyncClient, url: str):
        """GET with a short backoff for rate limits and transient 5xx errors."""
        last = None
        for attempt in range(3):
            resp = await client.get(url)
            if resp.status_code == 429 or resp.status_code >= 500:
                last = resp
                if attempt < 2:
                    wait = resp.headers.get("Retry-After")
                    delay = float(wait) if wait and wait.isdigit() else 1.5 * (attempt + 1)
                    await asyncio.sleep(min(delay, 8))
                    continue
            resp.raise_for_status()
            return resp
        last.raise_for_status()
        raise RuntimeError("unreachable")

    @staticmethod
    def _get(result: FetchResult, board: str, exc: Exception) -> None:
        result.boards_failed.append(board)
        result.errors.append(f"{board}: {type(exc).__name__}: {exc}")


class GreenhouseProvider(Provider):
    name = "greenhouse"
    supports_removal_detection = True

    def __init__(self, boards: list[str]):
        self.boards = boards

    def configured(self) -> bool:
        return bool(self.boards)

    async def _one(self, client: httpx.AsyncClient, board: str, result: FetchResult) -> None:
        url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true"
        r = await self._get_json(client, url)
        payload = r.json()
        jobs = payload.get("jobs", [])
        result.jobs_seen += len(jobs)
        for j in jobs:
            title = (j.get("title") or "").strip()
            if not is_internship(title):
                continue
            desc = clean_html(j.get("content", ""))
            if len(desc) < 40:
                continue
            result.jobs.append(
                Job(
                    source=self.name,
                    board=board,
                    external_id=str(j.get("id")),
                    company=board,
                    title=title,
                    location=(j.get("location") or {}).get("name", "") or "",
                    url=j.get("absolute_url", ""),
                    description=desc,
                    posted_at=j.get("updated_at", "") or "",
                )
            )
        result.boards_ok.append(board)

    async def fetch(self, client: httpx.AsyncClient) -> FetchResult:
        result = FetchResult()
        outcomes = await asyncio.gather(*(self._one(client, b, result) for b in self.boards), return_exceptions=True)
        for board, out in zip(self.boards, outcomes):
            if isinstance(out, Exception):
                self._get(result, board, out)
        return result


class AshbyProvider(Provider):
    name = "ashby"
    supports_removal_detection = True

    def __init__(self, orgs: list[str]):
        self.orgs = orgs

    def configured(self) -> bool:
        return bool(self.orgs)

    async def _one(self, client: httpx.AsyncClient, org: str, result: FetchResult) -> None:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{org}"
        r = await self._get_json(client, url)
        jobs = r.json().get("jobs", [])
        result.jobs_seen += len(jobs)
        for j in jobs:
            if j.get("isListed") is False:
                continue
            title = (j.get("title") or "").strip()
            if not is_internship(title):
                continue
            desc = clean_html(j.get("descriptionHtml") or j.get("descriptionPlain") or "")
            if len(desc) < 40:
                continue
            result.jobs.append(
                Job(
                    source=self.name,
                    board=org,
                    external_id=str(j.get("id")),
                    company=org,
                    title=title,
                    location=j.get("location", "") or "",
                    url=j.get("jobUrl", "") or "",
                    description=desc,
                    employment_type=j.get("employmentType", "") or "",
                    posted_at=j.get("publishedAt", "") or "",
                )
            )
        result.boards_ok.append(org)

    async def fetch(self, client: httpx.AsyncClient) -> FetchResult:
        result = FetchResult()
        outcomes = await asyncio.gather(*(self._one(client, o, result) for o in self.orgs), return_exceptions=True)
        for org, out in zip(self.orgs, outcomes):
            if isinstance(out, Exception):
                self._get(result, org, out)
        return result


class LeverProvider(Provider):
    name = "lever"
    supports_removal_detection = True

    def __init__(self, sites: list[str]):
        self.sites = sites

    def configured(self) -> bool:
        return bool(self.sites)

    async def _one(self, client: httpx.AsyncClient, site: str, result: FetchResult) -> None:
        url = f"https://api.lever.co/v0/postings/{site}?mode=json"
        r = await self._get_json(client, url)
        jobs = r.json()
        result.jobs_seen += len(jobs)
        for j in jobs:
            title = (j.get("text") or "").strip()
            if not is_internship(title):
                continue
            cats = j.get("categories") or {}
            desc = clean_html(j.get("descriptionPlain") or j.get("description") or "")
            if len(desc) < 40:
                continue
            result.jobs.append(
                Job(
                    source=self.name,
                    board=site,
                    external_id=str(j.get("id")),
                    company=site,
                    title=title,
                    location=cats.get("location", "") or "",
                    url=j.get("hostedUrl", "") or "",
                    description=desc,
                    employment_type=cats.get("commitment", "") or "",
                    posted_at=str(j.get("createdAt", "")),
                )
            )
        result.boards_ok.append(site)

    async def fetch(self, client: httpx.AsyncClient) -> FetchResult:
        result = FetchResult()
        outcomes = await asyncio.gather(*(self._one(client, s, result) for s in self.sites), return_exceptions=True)
        for site, out in zip(self.sites, outcomes):
            if isinstance(out, Exception):
                self._get(result, site, out)
        return result


class AdzunaProvider(Provider):
    """Search API: results are a query slice, not a complete board.

    Because a posting can leave the search page while still being live, this
    adapter never expires listings. It only adds and refreshes.
    """

    name = "adzuna"
    supports_removal_detection = False

    def __init__(self, app_id: str, app_key: str, country: str, query: str):
        self.app_id = app_id
        self.app_key = app_key
        self.country = country
        self.query = query

    def configured(self) -> bool:
        return bool(self.app_id and self.app_key)

    async def fetch(self, client: httpx.AsyncClient) -> FetchResult:
        result = FetchResult()
        if not self.configured():
            return result
        url = f"https://api.adzuna.com/v1/api/jobs/{self.country}/search/1"
        params = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": self.query,
            "results_per_page": 50,
            "content-type": "application/json",
        }
        try:
            r = await client.get(url, params=params)
            if r.status_code == 429:
                result.boards_failed.append(self.country)
                result.errors.append("adzuna: rate limited (429)")
                return result
            r.raise_for_status()
            payload = r.json()
            jobs = payload.get("results", [])
            result.jobs_seen += len(jobs)
            for j in jobs:
                title = (j.get("title") or "").strip()
                if not is_internship(title):
                    continue
                desc = clean_html(j.get("description", ""))
                if len(desc) < 40:
                    continue
                result.jobs.append(
                    Job(
                        source=self.name,
                        board=f"{self.country}:{self.query}",
                        external_id=str(j.get("id")),
                        company=(j.get("company") or {}).get("display_name", "") or "",
                        title=title,
                        location=(j.get("location") or {}).get("display_name", "") or "",
                        url=j.get("redirect_url", ""),
                        description=desc,
                        posted_at=j.get("created", "") or "",
                    )
                )
            result.boards_ok.append(f"{self.country}:{self.query}")
        except Exception as exc:  # noqa: BLE001 - surfaced in source status
            self._get(result, self.country, exc)
        return result


def build_providers(cfg) -> list[Provider]:
    return [
        GreenhouseProvider(cfg.greenhouse_boards),
        AshbyProvider(cfg.ashby_orgs),
        LeverProvider(cfg.lever_sites),
        AdzunaProvider(cfg.adzuna_app_id, cfg.adzuna_app_key, cfg.adzuna_country, cfg.adzuna_query),
    ]


