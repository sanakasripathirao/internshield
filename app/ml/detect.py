"""Inference: probability, explicit indicators, and token-level evidence."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .features import extract_flags
from .risk import risk_band

_STOP = set(ENGLISH_STOP_WORDS)


class Detector:
    def __init__(self, artifacts_dir: Path):
        self.path = Path(artifacts_dir) / "model.joblib"
        self.artifact = None
        self.metrics = {}
        metrics_path = Path(artifacts_dir) / "metrics.json"
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if self.path.exists():
            self.artifact = joblib.load(self.path)

        self.pipeline = self.artifact["pipeline"] if self.artifact else None
        self.threshold = float(self.artifact["threshold"]) if self.artifact else 0.5
        self.model_version = (
            self.artifact["model_version"] if self.artifact else "rules-only"
        )

    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    def _top_tokens(self, text: str, limit: int = 8) -> list[dict]:
        """Word-level contributions: TF-IDF value x logistic-regression weight."""
        if not self.ready:
            return []
        try:
            features = self.pipeline.named_steps["features"]
            clf = self.pipeline.named_steps["clf"]
            matrix = features.transform([text])
            contrib = matrix.multiply(clf.coef_[0]).tocsr()
            names = features.get_feature_names_out()
        except Exception:
            return []

        order = sorted(
            zip(contrib.indices, contrib.data), key=lambda pair: float(pair[1]), reverse=True
        )
        out: list[dict] = []
        seen: set[str] = set()
        for idx, value in order:
            name = str(names[idx])
            if not name.startswith("word__"):
                continue
            token = name[len("word__"):]
            if len(token) < 3 or token in seen or float(value) <= 0:
                continue
            if " " not in token and token in _STOP:
                continue
            seen.add(token)
            out.append({"token": token, "weight": round(float(value), 3)})
            if len(out) >= limit:
                break
        return out

    def _assemble(self, text: str, hits: list[dict], score: float | None, tokens: list[dict]) -> dict:
        level, reasons = risk_band(score, hits, self.threshold)
        return {
            "ml_score": round(score, 4) if score is not None else None,
            "risk_level": level,
            "indicators": hits,
            "reasons": reasons,
            "model_reasons": tokens,
            "model_version": self.model_version,
            "threshold": round(self.threshold, 4),
            "policy_version": "2026.12-r2",
        }

    def analyze(self, text: str) -> dict:
        text = (text or "")[:20000]
        hits = extract_flags(text)
        score = None
        if self.ready and text.strip():
            score = float(self.pipeline.predict_proba([text])[0, 1])
        return self._assemble(text, hits, score, self._top_tokens(text))

    def analyze_many(self, texts: list[str]) -> list[dict]:
        """Batch version for ingestion: one vectorizer pass, no token evidence."""
        cleaned = [(t or "")[:20000] for t in texts]
        hits = [extract_flags(t) for t in cleaned]
        if self.ready and any(t.strip() for t in cleaned):
            scores = self.pipeline.predict_proba(cleaned)[:, 1]
        else:
            scores = [None] * len(cleaned)
        return [
            self._assemble(text, h, float(s) if s is not None else None, [])
            for text, h, s in zip(cleaned, hits, scores)
        ]
