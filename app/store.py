"""In-memory document/chunk/draft store.

Deliberately simple for a local demo: state lives in process memory and is
lost on restart. The interface (add/list/get/delete/search inputs) is the
seam where a real deployment would plug in Postgres+pgvector, Qdrant, etc.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.chunking import chunk_text
from app.embeddings import Embedder


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    source: str
    text: str
    embedding: list[float]
    position: int


@dataclass
class Document:
    document_id: str
    title: str
    source: str
    metadata: dict[str, Any]
    chunk_ids: list[str]
    created_at: str = field(default_factory=_now)


@dataclass
class Draft:
    draft_id: str
    subject: str
    body: str
    reply_text: str
    status: str  # pending | approved | rejected
    category: str
    priority: str
    escalate: bool
    citations: list[dict[str, Any]]
    confidence: float
    created_at: str = field(default_factory=_now)
    decided_at: str | None = None
    decision_note: str | None = None


class Store:
    def __init__(self, embedder: Embedder, chunk_max_chars: int = 800,
                 chunk_overlap_chars: int = 100) -> None:
        self.embedder = embedder
        self.chunk_max_chars = chunk_max_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self._lock = threading.Lock()
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.drafts: dict[str, Draft] = {}

    # -- documents -----------------------------------------------------
    def add_document(self, title: str, content: str, source: str = "api",
                     metadata: dict[str, Any] | None = None) -> Document:
        pieces = chunk_text(content, self.chunk_max_chars, self.chunk_overlap_chars)
        if not pieces:
            raise ValueError("Document content is empty")
        document_id = uuid.uuid4().hex[:12]
        chunk_ids: list[str] = []
        with self._lock:
            for position, piece in enumerate(pieces):
                chunk_id = f"{document_id}:{position}"
                # Title terms help retrieval for short chunks.
                embedding = self.embedder.embed(f"{title}\n{piece}")
                self.chunks[chunk_id] = Chunk(
                    chunk_id=chunk_id, document_id=document_id, title=title,
                    source=source, text=piece, embedding=embedding,
                    position=position,
                )
                chunk_ids.append(chunk_id)
            document = Document(
                document_id=document_id, title=title, source=source,
                metadata=metadata or {}, chunk_ids=chunk_ids,
            )
            self.documents[document_id] = document
        return document

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            document = self.documents.pop(document_id, None)
            if document is None:
                return False
            for chunk_id in document.chunk_ids:
                self.chunks.pop(chunk_id, None)
            return True

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self.chunks.values())

    # -- drafts ----------------------------------------------------------
    def add_draft(self, **kwargs: Any) -> Draft:
        draft = Draft(draft_id=uuid.uuid4().hex[:12], status="pending", **kwargs)
        with self._lock:
            self.drafts[draft.draft_id] = draft
        return draft

    def decide_draft(self, draft_id: str, decision: str,
                     note: str | None = None,
                     edited_text: str | None = None) -> Draft | None:
        """Approve/reject a pending draft. Returns None if unknown,
        raises ValueError if the draft was already decided."""
        with self._lock:
            draft = self.drafts.get(draft_id)
            if draft is None:
                return None
            if draft.status != "pending":
                raise ValueError(f"Draft already {draft.status}")
            draft.status = decision
            draft.decided_at = _now()
            draft.decision_note = note
            if edited_text:
                draft.reply_text = edited_text
            return draft

    def reset(self) -> None:
        with self._lock:
            self.documents.clear()
            self.chunks.clear()
            self.drafts.clear()
