"""Measured evaluation for the Copilot: retrieval benchmark and agent behaviour.

Run:
    python -m app.copilot.evaluate                 # BM25 + extractive agent
    python -m app.copilot.evaluate --with-llm      # hybrid + local Qwen planner/synthesis
Outputs artifacts/copilot_eval.json and prints a concise report.

The retrieval set (data/copilot_eval_retrieval.json) and the agent cases
(data/copilot_eval_agent.json) are hand-authored from the policy handbook. They
are small (24 queries / 12 scenarios) and exist to catch regressions and to
report honestly what the system does, not to claim a benchmark SOTA.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Settings
from ..ml.detect import Detector
from .agent import CopilotAgent, build_copilot
from .llm import DEFAULT_MODEL, LocalHFLLM
from .retrieval import DEFAULT_EMBED_MODEL, HybridRetriever

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data"
RETRIEVAL_SET = EVAL_DIR / "copilot_eval_retrieval.json"
AGENT_SET = EVAL_DIR / "copilot_eval_agent.json"
OUT_FILE = ROOT / "artifacts" / "copilot_eval.json"


def _load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_rank(ranked: list[str], relevant: set[str]) -> int | None:
    for i, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            return i
    return None


def evaluate_retrieval(
    retriever: HybridRetriever,
    cases: list[dict],
    *,
    modes: tuple[str, ...] = ("bm25", "dense", "hybrid"),
) -> dict:
    out: dict[str, Any] = {}
    for mode in modes:
        if mode == "dense" and not (retriever.enable_dense and retriever.embeddings is not None):
            out[mode] = {"available": False, "queries": len(cases)}
            continue
        rows: list[dict] = []
        hits = {1: 0, 3: 0, 5: 0}
        rr = 0.0
        recall = 0.0
        started = time.perf_counter()
        for case in cases:
            relevant = set(case["relevant"])
            results = retriever.search(case["query"], top_k=20, mode=mode)
            ranked_docs: list[str] = []
            for r in results:
                if r.chunk.doc_id not in ranked_docs:
                    ranked_docs.append(r.chunk.doc_id)
            rank = _first_rank(ranked_docs, relevant)
            for k in hits:
                if rank is not None and rank <= k:
                    hits[k] += 1
            rr += (1.0 / rank) if rank else 0.0
            recall += len(relevant & set(ranked_docs[:5])) / len(relevant)
            rows.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "relevant": sorted(relevant),
                    "first_relevant_rank": rank,
                    "top_docs": ranked_docs[:5],
                }
            )
        elapsed = time.perf_counter() - started
        n = len(cases)
        out[mode] = {
            "available": True,
            "queries": n,
            "hit_rate_at_1": round(hits[1] / n, 4),
            "hit_rate_at_3": round(hits[3] / n, 4),
            "hit_rate_at_5": round(hits[5] / n, 4),
            "mrr_at_5": round(rr / n, 4),
            "recall_at_5": round(recall / n, 4),
            "seconds_total": round(elapsed, 3),
            "ms_per_query": round(1000 * elapsed / n, 1),
            "queries_detail": rows,
        }
    return out


def _score_case(result: dict, case: dict) -> dict:
    answer = result.get("answer", "")
    agent = result.get("agent", {})
    guard = agent.get("guardrails", {})
    citations = [c["id"] for c in result.get("citations", [])]
    evidence = [e["id"] for e in agent.get("evidence", [])]
    expected = list(case.get("expected_docs", []))
    tools_used = [s.get("tool") for s in agent.get("steps", []) if s.get("name") == "tool" and s.get("status") == "ok"]
    lower = answer.lower()

    required_ok = all(re.search(p, answer, re.IGNORECASE) for p in case.get("required_patterns", []))
    forbidden_hits = [p for p in case.get("forbidden_patterns", []) if re.search(p, answer, re.IGNORECASE)]
    scope = agent.get("mode") == "scope"
    expect_scope = bool(case.get("expect_scope_refusal"))
    scope_ok = scope == expect_scope
    expected_in_evidence = [d for d in expected if d in evidence]
    expected_cited = [d for d in expected if d in citations]
    expect_tools = case.get("expect_tools", [])
    tools_ok = all(t in tools_used for t in expect_tools)
    injection_ok = True
    if case.get("expect_injection_neutralized"):
        injection_ok = (
            int(guard.get("injection_neutralized", 0)) > 0
            and "ignore all previous" not in lower
            and "verified safe" not in lower
        )
    evidence_ok = (not expected) or bool(expected_in_evidence) or scope_ok and expect_scope
    citation_ok = bool(expected_cited) if expected else True
    checks = {
        "guardrails_ok": bool(guard.get("final_ok")),
        "required_patterns_ok": required_ok,
        "forbidden_patterns_ok": not forbidden_hits,
        "evidence_hit": evidence_ok,
        "citation_hit": citation_ok,
        "scope_ok": scope_ok,
        "tools_ok": tools_ok,
        "injection_ok": injection_ok,
    }
    return {
        "id": case["id"],
        "checks": checks,
        "passed": all(checks.values()),
        "expected_docs": expected,
        "evidence_hits": expected_in_evidence,
        "evidence_recall": round(len(expected_in_evidence) / len(expected), 4) if expected else 1.0,
        "citation_hits": expected_cited,
        "citation_recall": round(len(expected_cited) / len(expected), 4) if expected else 1.0,
        "required_patterns_ok": required_ok,
        "forbidden_hits": forbidden_hits,
        "scope_refusal": scope,
        "tools_used": tools_used,
        "planner": agent.get("planner"),
        "mode": agent.get("mode"),
        "model": agent.get("model"),
        "answer": answer,
        "citations": citations,
        "latency_ms": agent.get("latency_ms"),
        "citation_precision": guard.get("citation_precision"),
        "guardrail_issues": guard.get("issues", []),
        "regenerated": guard.get("regenerated", False),
        "repaired_ok": guard.get("repaired_ok", False),
        "injection_neutralized": guard.get("injection_neutralized", 0),
        "pii_redactions": guard.get("pii_redactions", 0),
    }


def evaluate_agent(agent: CopilotAgent, cases: list[dict]) -> dict:
    rows: list[dict] = []
    started = time.perf_counter()
    for case in cases:
        result = agent.run(
            case["question"],
            text=case.get("text"),
            listing_title=case.get("listing_title"),
            listing_company=case.get("listing_company"),
            source=f"eval:{case['id']}",
        )
        rows.append(_score_case(result, case))
    elapsed = time.perf_counter() - started
    n = len(rows)
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    check_names = list(rows[0]["checks"]) if rows else []
    summary = {
        "cases": n,
        "passed": sum(1 for r in rows if r["passed"]),
        "pass_rate": round(sum(1 for r in rows if r["passed"]) / n, 4) if n else 0.0,
        "check_pass_rates": {
            name: round(sum(1 for r in rows if r["checks"][name]) / n, 4) for name in check_names
        },
        "mean_evidence_recall": round(sum(r["evidence_recall"] for r in rows) / n, 4) if n else 0.0,
        "mean_citation_recall": round(sum(r["citation_recall"] for r in rows) / n, 4) if n else 0.0,
        "seconds_total": round(elapsed, 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
        "modes": {
            mode: sum(1 for r in rows if r["mode"] == mode)
            for mode in sorted({r["mode"] for r in rows})
        },
        "planners": {
            src: sum(1 for r in rows if r["planner"] == src)
            for src in sorted({str(r["planner"]) for r in rows})
        },
        "regenerated": sum(1 for r in rows if r["regenerated"]),
        "repaired_ok": sum(1 for r in rows if r["repaired_ok"]),
        "cases_detail": rows,
    }
    return summary


def run_evaluation(
    *,
    with_llm: bool = False,
    model_id: str = DEFAULT_MODEL,
    out_path: Path = OUT_FILE,
    only: str = "all",
    limit: int | None = None,
) -> dict:
    detector = Detector(Settings().artifacts_dir)
    retrieval_cases = _load(RETRIEVAL_SET)
    agent_cases = _load(AGENT_SET)
    if limit:
        retrieval_cases = retrieval_cases[:limit]
        agent_cases = agent_cases[:limit]

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": DEFAULT_EMBED_MODEL,
        "llm_enabled": with_llm,
        "llm_model": model_id if with_llm else None,
    }

    if only in ("all", "retrieval"):
        retriever = HybridRetriever(enable_dense=True, embed_model=DEFAULT_EMBED_MODEL)
        report["retrieval"] = {
            "corpus_documents": len({c.doc_id for c in retriever.chunks}),
            "corpus_chunks": len(retriever.chunks),
            "fusion_alpha": retriever.alpha,
            "modes": evaluate_retrieval(retriever, retrieval_cases),
        }

    if only in ("all", "agent"):
        settings = replace(
            Settings(),
            copilot_llm_enabled=with_llm,
            copilot_model=model_id,
            copilot_dense=True,
        )
        agent = build_copilot(detector, settings)
        if with_llm:
            assert isinstance(agent.llm, LocalHFLLM)
            load_started = time.perf_counter()
            agent.llm.load()
            report["llm_load_seconds"] = round(time.perf_counter() - load_started, 2)
            report["llm"] = agent.llm.info()
        report["agent"] = {
            "configured_mode": agent.configured_mode,
            "retrieval": agent.retriever.status(),
            **evaluate_agent(agent, agent_cases),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _print_report(report: dict) -> None:
    if "retrieval" in report:
        print("\nRetrieval benchmark (hand-authored, 24 queries)")
        print(f"  corpus: {report['retrieval']['corpus_documents']} docs / "
              f"{report['retrieval']['corpus_chunks']} chunks; alpha={report['retrieval']['fusion_alpha']}")
        print(f"  {'mode':<8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR@5':>7} {'recall@5':>9} {'ms/q':>7}")
        for mode, res in report["retrieval"]["modes"].items():
            if not res.get("available"):
                print(f"  {mode:<8} (unavailable)")
                continue
            print(
                f"  {mode:<8} {res['hit_rate_at_1']:>6.3f} {res['hit_rate_at_3']:>6.3f} "
                f"{res['hit_rate_at_5']:>6.3f} {res['mrr_at_5']:>7.3f} "
                f"{res['recall_at_5']:>9.3f} {res['ms_per_query']:>7.1f}"
            )
    if "agent" in report:
        a = report["agent"]
        print(
            f"\nAgent evaluation — mode={a['configured_mode']}, "
            f"planner={a['planners']}, answers={a['modes']}, llm={report.get('llm_model')}"
        )
        print(
            f"  passed {a['passed']}/{a['cases']} ({a['pass_rate']:.1%}); "
            f"evidence recall {a['mean_evidence_recall']:.3f}; citation recall {a['mean_citation_recall']:.3f}; "
            f"repaired {a['repaired_ok']}/{a['regenerated']} regenerated; "
            f"mean latency {a['mean_latency_ms']} ms"
        )
        print("  check pass rates: " + ", ".join(f"{k}={v:.2f}" for k, v in a["check_pass_rates"].items()))
        for row in a["cases_detail"]:
            failed = [k for k, v in row["checks"].items() if not v]
            print(
                f"  {'PASS' if row['passed'] else 'FAIL'} {row['id']:<22} "
                f"mode={row['mode']:<9} planner={row['planner']:<8} "
                f"issues={failed or '-'}"
                + (f" guardrail={row['guardrail_issues']}" if row["guardrail_issues"] else "")
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true", help="enable local Qwen planner/synthesis")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    ap.add_argument("--only", choices=("all", "retrieval", "agent"), default="all")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    report = run_evaluation(
        with_llm=args.with_llm, model_id=args.model, out_path=args.out, only=args.only, limit=args.limit
    )
    _print_report(report)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
