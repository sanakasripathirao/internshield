"""Hybrid retrieval over the safety handbook.

Lexical BM25 is implemented in pure Python so the base deployment always has
working retrieval. Dense scores come from a PyTorch-backed SentenceTransformer
(all-MiniLM-L6-v2) and are fused with BM25 when the optional Copilot
dependencies and committed embedding artifact are available.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .corpus import DEFAULT_CORPUS_DIR, ROOT, Chunk, Corpus, load_corpus

DEFAULT_ARTIFACTS_DIR = ROOT / "artifacts"
INDEX_FILE = "copilot_index.json"
EMBEDDINGS_FILE = "copilot_embeddings.npy"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_ALPHA = 0.45  # BM25 weight; dense weight is 1 - alpha

_STOP = {
    "a", "about", "above", "after", "again", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during",
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such",
    "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there",
    "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself",
    "yourselves",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with a very light plural stemmer."""
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if raw in _STOP:
            continue
        token = raw
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        if len(token) < 2 or token in _STOP:
            continue
        out.append(token)
    return out


class BM25:
    """Okapi BM25 with the Lucene-style non-negative idf."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(t) for t in documents]
        self.n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / self.n) if self.n else 0.0
        self.tfs = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1.0 + (self.n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        self.vocab = set(df)

    def scores(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.n:
            return [0.0] * self.n
        q_counts = Counter(q_tokens)
        out: list[float] = []
        for tf, doc_len in zip(self.tfs, (len(d) for d in self.docs)):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl if self.avgdl else 0.0))
            for term, q_weight in q_counts.items():
                freq = tf.get(term, 0)
                if not freq:
                    continue
                score += q_weight * self.idf[term] * (freq * (self.k1 + 1.0)) / (freq + norm)
            out.append(score)
        return out


@dataclass
class Retrieved:
    chunk: Chunk
    bm25_raw: float
    bm25_norm: float
    dense: float | None
    fused: float
    rank_bm25: int | None = None
    rank_dense: int | None = None

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "heading": self.chunk.heading,
            "text": self.chunk.text,
            "score": round(self.fused, 4),
            "scores": {
                "bm25": round(self.bm25_raw, 4),
                "bm25_norm": round(self.bm25_norm, 4),
                "dense": round(self.dense, 4) if self.dense is not None else None,
                "fused": round(self.fused, 4),
            },
            "ranks": {"bm25": self.rank_bm25, "dense": self.rank_dense},
        }


class HybridRetriever:
    def __init__(
        self,
        corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
        artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
        *,
        enable_dense: bool = True,
        embed_model: str = DEFAULT_EMBED_MODEL,
        alpha: float = DEFAULT_ALPHA,
    ):
        self.corpus_dir = Path(corpus_dir)
        self.artifacts_dir = Path(artifacts_dir)
        self.enable_dense = enable_dense
        self.embed_model = embed_model
        self.alpha = alpha
        self.corpus: Corpus = load_corpus(self.corpus_dir)
        self.chunks: list[Chunk] = list(self.corpus.chunks)
        self.embeddings: np.ndarray | None = None
        self.index_loaded = False
        self.index_stale = False
        self.embedding_model = embed_model
        self.embedding_dim = 0
        self._encoder = None
        self._encoder_lock = threading.Lock()
        self._encoder_error = ""
        self._load_index_artifact()

        self.bm25 = BM25([c.search_text for c in self.chunks])
        self._chunk_index = {c.id: i for i, c in enumerate(self.chunks)}

    def _load_index_artifact(self) -> None:
        path = self.artifacts_dir / INDEX_FILE
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._encoder_error = f"could not read index: {exc}"
            return
        sha = data.get("corpus_sha256", "")
        if sha and sha != self.corpus.sha256:
            self.index_stale = True
            return
        chunks = [Chunk.from_dict(c) for c in data.get("chunks", [])]
        if not chunks:
            return
        self.chunks = chunks
        self.index_loaded = True
        self.embedding_model = data.get("embedding_model") or self.embed_model
        self.embedding_dim = int(data.get("embedding_dim") or 0)
        emb_path = self.artifacts_dir / EMBEDDINGS_FILE
        if self.enable_dense and emb_path.exists():
            try:
                emb = np.load(emb_path, allow_pickle=False)
                if emb.ndim == 2 and emb.shape[0] == len(chunks) and emb.shape[1] == self.embedding_dim:
                    self.embeddings = emb.astype(np.float32)
                else:
                    self._encoder_error = "embedding shape does not match index"
            except (OSError, ValueError) as exc:
                self._encoder_error = f"could not load embeddings: {exc}"

    @property
    def dense_ready(self) -> bool:
        return bool(self.enable_dense and self.embeddings is not None and not self._encoder_error_before_load())

    def _encoder_error_before_load(self) -> bool:
        return bool(self._encoder_error and self._encoder is None)

    def _ensure_encoder(self) -> bool:
        if not self.enable_dense or self.embeddings is None:
            return False
        if self._encoder is not None:
            return True
        with self._encoder_lock:
            if self._encoder is not None:
                return True
            if self._encoder_error:
                return False
            try:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(self.embedding_model, device="cpu")
            except Exception as exc:  # noqa: BLE001 - optional dependency at runtime
                self._encoder_error = f"{type(exc).__name__}: {exc}"
                return False
        return True

    def _dense_scores(self, query: str) -> list[float] | None:
        if not self._ensure_encoder():
            return None
        assert self.embeddings is not None and self._encoder is not None
        vector = self._encoder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0]
        return [float(x) for x in np.dot(self.embeddings, vector)]

    @staticmethod
    def _ranks(scores: list[float]) -> list[int]:
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ranks = [0] * len(scores)
        for pos, idx in enumerate(order, 1):
            ranks[idx] = pos
        return ranks

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[Retrieved]:
        """Return chunks ranked by BM25, dense cosine, or the fused score."""
        query = (query or "").strip()
        if not query or not self.chunks:
            return []
        bm_scores = self.bm25.scores(query)
        max_bm = max(bm_scores) if bm_scores else 0.0
        bm_norm = [(s / max_bm if max_bm > 0 else 0.0) for s in bm_scores]
        use_dense = mode in ("hybrid", "dense") and self.enable_dense and self.embeddings is not None
        dense_scores = self._dense_scores(query) if use_dense else None
        if dense_scores is None:
            if mode == "dense":
                mode = "bm25"
            fused = bm_norm if mode == "hybrid" else bm_scores
        elif mode == "dense":
            fused = dense_scores
        else:
            fused = [
                self.alpha * bm_norm[i] + (1.0 - self.alpha) * max(0.0, dense_scores[i])
                for i in range(len(self.chunks))
            ]

        bm_rank = self._ranks(bm_scores)
        dense_rank = self._ranks(dense_scores) if dense_scores is not None else None
        order = sorted(
            range(len(self.chunks)),
            key=lambda i: (fused[i], bm_scores[i], dense_scores[i] if dense_scores else 0.0),
            reverse=True,
        )
        out: list[Retrieved] = []
        for i in order[: max(1, top_k)]:
            out.append(
                Retrieved(
                    chunk=self.chunks[i],
                    bm25_raw=float(bm_scores[i]),
                    bm25_norm=float(bm_norm[i]),
                    dense=float(dense_scores[i]) if dense_scores is not None else None,
                    fused=float(fused[i]),
                    rank_bm25=bm_rank[i],
                    rank_dense=dense_rank[i] if dense_rank is not None else None,
                )
            )
        return out

    def doc_ranking(self, results: list[Retrieved]) -> list[dict]:
        """Collapse chunk hits to unique documents, keeping each doc's best hit."""
        seen: set[str] = set()
        out: list[dict] = []
        for r in results:
            if r.chunk.doc_id in seen:
                continue
            seen.add(r.chunk.doc_id)
            out.append(
                {
                    "id": r.chunk.doc_id,
                    "title": r.chunk.title,
                    "heading": r.chunk.heading,
                    "score": round(r.fused, 4),
                    "chunk_id": r.chunk.id,
                    "text": r.chunk.text,
                }
            )
        return out

    def status(self) -> dict:
        return {
            "index_loaded": self.index_loaded,
            "index_stale": self.index_stale,
            "documents": len({c.doc_id for c in self.chunks}),
            "chunks": len(self.chunks),
            "corpus_sha256": self.corpus.sha256[:12],
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "dense_available": bool(self.enable_dense and self.embeddings is not None),
            "dense_ready": self.dense_ready,
            "fusion_alpha": self.alpha,
            "dense_error": self._encoder_error,
            "mode": "hybrid" if self.dense_ready else "bm25",
        }
