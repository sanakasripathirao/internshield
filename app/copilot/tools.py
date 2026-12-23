"""Agent tools available to the Copilot planner and reflection step."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from ..ml.features import RED_FLAGS
from ..ml.risk import POLICY_VERSION
from .guardrails import mask_snippet
from .retrieval import HybridRetriever, Retrieved

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "analyze_listing": {
        "description": "Run InternShield's detector on the pasted listing. No arguments.",
        "args": {},
    },
    "search_handbook": {
        "description": "Hybrid search over the internship-safety handbook. Args: query (string), top_k (optional 1-8).",
        "args": {"query": "string", "top_k": "integer (optional)"},
    },
    "list_red_flags": {
        "description": "List all 14 red-flag rules with severity. No arguments.",
        "args": {},
    },
    "model_card": {
        "description": "Get detector metrics, threshold, policy version and known limits. No arguments.",
        "args": {},
    },
}


def mask_analysis(analysis: dict) -> dict:
    """Copy an assessment with quoted snippets and tokens PII-redacted."""
    safe = copy.deepcopy(analysis or {})
    for indicator in safe.get("indicators", []):
        if "snippet" in indicator:
            indicator["snippet"] = mask_snippet(str(indicator["snippet"]))
    for token in safe.get("model_reasons", []):
        if "token" in token:
            token["token"] = mask_snippet(str(token["token"]))
    return safe


@dataclass
class ToolContext:
    detector: Any
    retriever: HybridRetriever
    listing_text: str | None = None
    retrieval_mode: str = "hybrid"
    retrieval_top_k: int = 5
    raw_analysis: dict | None = None
    analysis: dict | None = None
    retrieved: dict[str, Retrieved] = field(default_factory=dict)
    search_queries: list[str] = field(default_factory=list)
    search_summaries: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)

    def add_retrieved(self, results: list[Retrieved]) -> None:
        for r in results:
            prev = self.retrieved.get(r.chunk.id)
            if prev is None or r.fused > prev.fused:
                self.retrieved[r.chunk.id] = r

    def ranked_chunks(self) -> list[Retrieved]:
        return sorted(
            self.retrieved.values(),
            key=lambda r: (r.fused, r.bm25_raw, r.dense if r.dense is not None else 0.0),
            reverse=True,
        )

    def retrieved_doc_ids(self) -> set[str]:
        return {r.chunk.doc_id for r in self.retrieved.values()}

    def doc_ranking(self) -> list[dict]:
        seen: set[str] = set()
        out: list[dict] = []
        for r in self.ranked_chunks():
            if r.chunk.doc_id in seen:
                continue
            seen.add(r.chunk.doc_id)
            out.append(
                {
                    "id": r.chunk.doc_id,
                    "title": r.chunk.title,
                    "heading": r.chunk.heading,
                    "chunk_id": r.chunk.id,
                    "score": round(r.fused, 4),
                    "bm25": round(r.bm25_raw, 4),
                    "dense": round(r.dense, 4) if r.dense is not None else None,
                    "text": r.chunk.text,
                }
            )
        return out

    def best_retrieval_scores(self) -> tuple[float, float | None]:
        chunks = self.ranked_chunks()
        if not chunks:
            return 0.0, None
        dense_values = [r.dense for r in chunks if r.dense is not None]
        return max(r.bm25_raw for r in chunks), (max(dense_values) if dense_values else None)


@dataclass
class ToolOutcome:
    name: str
    args: dict
    status: str
    summary: str
    data: Any
    duration_ms: int

    @property
    def tool(self) -> str:
        """Alias for ``name`` used by the agent's trace and notes."""
        return self.name

    def trace(self) -> dict:
        return {
            "tool": self.name,
            "args": self.args,
            "status": self.status,
            "summary": self.summary,
            "duration_ms": self.duration_ms,
        }


def execute_tool(name: str, args: dict | None, ctx: ToolContext) -> ToolOutcome:
    started = time.perf_counter()
    args = dict(args or {})
    try:
        if name == "analyze_listing":
            if not ctx.listing_text:
                return ToolOutcome(name, {}, "skipped", "no listing was provided", None, _ms(started))
            raw = ctx.detector.analyze(ctx.listing_text)
            ctx.raw_analysis = raw
            ctx.analysis = mask_analysis(raw)
            critical = [i["id"] for i in raw.get("indicators", []) if i.get("severity") == "critical"]
            score = raw.get("ml_score")
            summary = (
                f"risk_level={raw['risk_level']}; model_score="
                f"{'n/a' if score is None else f'{score:.3f}'}; "
                f"indicators={len(raw.get('indicators', []))}; critical={','.join(critical) or 'none'}"
            )
            return ToolOutcome(name, {}, "ok", summary, ctx.analysis, _ms(started))

        if name == "search_handbook":
            query = str(args.get("query") or "").strip()[:240]
            if not query:
                return ToolOutcome(name, {"query": ""}, "error", "empty search query", None, _ms(started))
            try:
                top_k = int(args.get("top_k", ctx.retrieval_top_k))
            except (TypeError, ValueError):
                top_k = ctx.retrieval_top_k
            top_k = max(1, min(top_k, 8))
            results = ctx.retriever.search(query, top_k=top_k, mode=ctx.retrieval_mode)
            ctx.add_retrieved(results)
            ctx.search_queries.append(query)
            docs = {r.chunk.doc_id for r in results}
            used_dense = any(r.dense is not None for r in results)
            summary = (
                f"{len(results)} chunks from {len(docs)} docs; "
                f"mode={'hybrid' if used_dense else 'bm25'}; "
                f"top={results[0].chunk.doc_id if results else 'none'}"
            )
            info = {
                "query": query,
                "top_k": top_k,
                "chunks": len(results),
                "docs": sorted(docs),
                "top_score": round(results[0].fused, 4) if results else 0.0,
            }
            ctx.search_summaries.append(info)
            return ToolOutcome(name, {"query": query, "top_k": top_k}, "ok", summary,
                               [r.as_dict() for r in results], _ms(started))

        if name == "list_red_flags":
            groups: dict[str, list[dict]] = {"critical": [], "strong": [], "weak": []}
            for flag in RED_FLAGS:
                groups.setdefault(flag.severity, []).append(
                    {"id": flag.id, "label": flag.label, "why": flag.why}
                )
            counts = {k: len(v) for k, v in groups.items()}
            summary = f"{len(RED_FLAGS)} rules; " + ", ".join(f"{k}={v}" for k, v in counts.items())
            return ToolOutcome(name, {}, "ok", summary, groups, _ms(started))

        if name == "model_card":
            metrics = ctx.detector.metrics or {}
            holdout = metrics.get("holdout") or {}
            summary = (
                f"version={ctx.detector.model_version}; threshold={ctx.detector.threshold:.4f}; "
                f"holdout_roc_auc={holdout.get('roc_auc', 'n/a')}; "
                f"holdout_pr_auc={holdout.get('pr_auc', 'n/a')}; policy={POLICY_VERSION}"
            )
            data = {
                "model_version": ctx.detector.model_version,
                "threshold": round(float(ctx.detector.threshold), 4),
                "policy_version": POLICY_VERSION,
                "metrics": metrics,
                "note": "EMSCAD 2012-2014, fraud-enriched; not calibrated to the live feed; score is not proof.",
            }
            return ToolOutcome(name, {}, "ok", summary, data, _ms(started))

        return ToolOutcome(name, args, "error", "unknown tool", None, _ms(started))
    except Exception as exc:  # noqa: BLE001 - always leave a trace, never crash the agent
        return ToolOutcome(name, args, "error", f"{type(exc).__name__}: {exc}", None, _ms(started))


def _ms(started: float) -> int:
    return max(1, int(round((time.perf_counter() - started) * 1000)))
