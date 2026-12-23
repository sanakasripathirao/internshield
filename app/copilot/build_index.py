"""Build the committed Copilot retrieval index.

Run:  python -m app.copilot.build_index
Writes artifacts/copilot_index.json and artifacts/copilot_embeddings.npy.
The base app can run BM25-only from the corpus; the embeddings unlock hybrid
retrieval and require ``pip install -r requirements-copilot.txt``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .corpus import DEFAULT_CORPUS_DIR, ROOT, load_corpus
from .retrieval import (
    DEFAULT_ALPHA,
    DEFAULT_EMBED_MODEL,
    EMBEDDINGS_FILE,
    INDEX_FILE,
    HybridRetriever,
)


def build_index(
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    artifacts_dir: Path = ROOT / "artifacts",
    embed_model: str = DEFAULT_EMBED_MODEL,
    *,
    dense: bool = True,
) -> dict:
    corpus = load_corpus(corpus_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    dim = 0
    if dense:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(embed_model, device="cpu")
        vectors = encoder.encode(
            [c.search_text for c in corpus.chunks],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(vectors, dtype=np.float32)
        dim = int(embeddings.shape[1])
        np.save(artifacts_dir / EMBEDDINGS_FILE, embeddings)
    else:
        (artifacts_dir / EMBEDDINGS_FILE).unlink(missing_ok=True)

    data = {
        "schema_version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_sha256": corpus.sha256,
        "documents": len(corpus.docs),
        "chunk_count": len(corpus.chunks),
        "embedding_model": embed_model if dense else None,
        "embedding_dim": dim,
        "fusion_alpha": DEFAULT_ALPHA,
        "chunks": [c.as_dict() for c in corpus.chunks],
    }
    (artifacts_dir / INDEX_FILE).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--no-dense", action="store_true")
    args = ap.parse_args()

    data = build_index(args.corpus, args.out, args.embed_model, dense=not args.no_dense)
    print(
        f"Indexed {data['chunk_count']} chunks from {data['documents']} documents "
        f"(dense={bool(data['embedding_dim'])}, dim={data['embedding_dim']}) -> {args.out}"
    )
    check = HybridRetriever(
        corpus_dir=args.corpus,
        artifacts_dir=args.out,
        enable_dense=not args.no_dense,
        embed_model=args.embed_model,
    )
    print(json.dumps(check.status(), indent=2))


if __name__ == "__main__":
    main()
