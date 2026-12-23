"""Curated internship-safety handbook -> documents and citable chunks.

The corpus is deliberately small and hand-written from the same policy that
powers the detector: every red-flag rule has one explainer, plus guidance for
verification, reporting, privacy and the limits of a risk score. No web pages
are ingested at answer time, so the model's sources are reviewable in git.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_DIR = ROOT / "data" / "copilot_corpus"
ALLOWED_TYPES = {"red_flag", "guidance"}


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    type: str
    flags: tuple[str, ...] = ()
    related: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    body: str = ""
    source: str = ""


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    heading: str
    ordinal: int
    text: str
    flags: tuple[str, ...] = ()
    related: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    @property
    def search_text(self) -> str:
        return f"{self.title} {self.heading}\n{self.text}"

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "heading": self.heading,
            "ordinal": self.ordinal,
            "text": self.text,
            "flags": list(self.flags),
            "related": list(self.related),
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(
            id=d["id"],
            doc_id=d["doc_id"],
            title=d["title"],
            heading=d["heading"],
            ordinal=int(d.get("ordinal", 0)),
            text=d["text"],
            flags=tuple(d.get("flags") or ()),
            related=tuple(d.get("related") or ()),
            tags=tuple(d.get("tags") or ()),
        )


@dataclass(frozen=True)
class Corpus:
    docs: dict[str, Doc]
    chunks: list[Chunk]
    sha256: str = ""
    source_dir: str = ""

    def doc_ids(self) -> set[str]:
        return set(self.docs)

    def chunk_by_id(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    def citation(self, doc_id: str, heading: str = "") -> dict:
        doc = self.docs[doc_id]
        return {
            "id": doc.id,
            "title": doc.title,
            "heading": heading,
            "type": doc.type,
        }


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def _tuple(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _parse(raw: str) -> tuple[dict[str, str], str]:
    """Parse the tiny YAML subset used by the handbook (key: value only)."""
    text = raw.lstrip("\ufeff").replace("\r\n", "\n")
    if not text.startswith("---\n"):
        raise ValueError("missing frontmatter")
    end = text.find("\n---", 4)
    if end == -1:
        raise ValueError("unterminated frontmatter")
    meta: dict[str, str] = {}
    for line in text[4:end].splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"bad frontmatter line: {line!r}")
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")
    body = text[end + 4 :].lstrip("\n")
    return meta, body


def chunk_document(doc: Doc) -> list[Chunk]:
    """Split on H2 headings and keep the intro as an Overview chunk."""
    body = doc.body.strip()
    if not body:
        return []
    # Drop the markdown H1 title line if present; the title is already metadata.
    body = re.sub(r"\A#\s+.+?\n+", "", body, count=1)
    parts = re.split(r"(?m)^##\s+(.+?)\s*$", body)
    sections: list[tuple[str, str]] = []
    intro = parts[0].strip()
    if intro:
        sections.append(("Overview", intro))
    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        text = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if text:
            sections.append((heading, text))

    chunks: list[Chunk] = []
    for ordinal, (heading, text) in enumerate(sections):
        chunks.append(
            Chunk(
                id=f"{doc.id}#{_slug(heading)}",
                doc_id=doc.id,
                title=doc.title,
                heading=heading,
                ordinal=ordinal,
                text=text,
                flags=doc.flags,
                related=doc.related,
                tags=doc.tags,
            )
        )
    return chunks


def load_corpus(path: Path | str = DEFAULT_CORPUS_DIR) -> Corpus:
    directory = Path(path)
    if not directory.is_dir():
        raise FileNotFoundError(f"Copilot corpus not found: {directory}")
    docs: dict[str, Doc] = {}
    chunks: list[Chunk] = []
    digest = hashlib.sha256()
    for file in sorted(directory.glob("*.md")):
        raw = file.read_text(encoding="utf-8")
        meta, body = _parse(raw)
        doc_id = meta.get("id") or file.stem
        if doc_id in docs:
            raise ValueError(f"duplicate corpus id: {doc_id}")
        title = meta.get("title") or doc_id.replace("_", " ").title()
        doc_type = meta.get("type", "guidance")
        if doc_type not in ALLOWED_TYPES:
            raise ValueError(f"unknown corpus type for {doc_id}: {doc_type}")
        doc = Doc(
            id=doc_id,
            title=title,
            type=doc_type,
            flags=_tuple(meta.get("flags", "")),
            related=_tuple(meta.get("related", "")),
            tags=_tuple(meta.get("tags", "")),
            body=body,
            source=file.name,
        )
        docs[doc_id] = doc
        chunks.extend(chunk_document(doc))
        digest.update(f"{file.name}\0".encode())
        digest.update(raw.replace("\r\n", "\n").encode("utf-8"))
        digest.update(b"\0")

    if not docs:
        raise ValueError(f"no markdown documents found in {directory}")
    for doc in docs.values():
        for link in doc.related:
            if link not in docs:
                raise ValueError(f"{doc.id} relates to missing document {link}")
    return Corpus(
        docs=docs,
        chunks=chunks,
        sha256=digest.hexdigest(),
        source_dir=str(directory),
    )


def corpus_from_artifact(chunks: list[dict], sha256: str = "") -> Corpus:
    """Rebuild a corpus view from the committed retrieval index."""
    parsed = [Chunk.from_dict(c) for c in chunks]
    docs: dict[str, Doc] = {}
    for chunk in parsed:
        if chunk.doc_id in docs:
            continue
        first = chunk
        docs[chunk.doc_id] = Doc(
            id=chunk.doc_id,
            title=chunk.title,
            type=("red_flag" if chunk.flags else "guidance"),
            flags=chunk.flags,
            related=chunk.related,
            tags=chunk.tags,
            body=first.text,
            source=f"{chunk.doc_id}.md",
        )
    return Corpus(docs=docs, chunks=parsed, sha256=sha256)
