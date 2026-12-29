"""FastAPI application: Enterprise RAG + AI Support Copilot.

Run locally:  uvicorn app.main:app --reload
Docs:         http://127.0.0.1:8000/docs
Auth:         X-API-Key header (see .env.example for demo keys/roles).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status

from app import __version__
from app.answering import answer_query, draft_reply
from app.auth import Role, require_role
from app.config import get_settings
from app.embeddings import build_embedder
from app.retrieval import hybrid_search
from app.schemas import (
    AnswerOut,
    AnswerRequest,
    DocumentIngest,
    DocumentOut,
    DraftCreate,
    DraftDecision,
    DraftOut,
    SearchHit,
    SearchRequest,
    TicketRequest,
    TriageOut,
)
from app.store import Document, Draft, Store
from app.triage import classify_ticket

settings = get_settings()
store = Store(
    embedder=build_embedder(settings),
    chunk_max_chars=settings.chunk_max_chars,
    chunk_overlap_chars=settings.chunk_overlap_chars,
)

SAMPLE_DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


def load_sample_docs() -> int:
    """Ingest bundled sample docs once (idempotent by title)."""
    if not SAMPLE_DOCS_DIR.is_dir():
        return 0
    existing = {doc.title for doc in store.documents.values()}
    loaded = 0
    for path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
        title = path.stem.replace("-", " ").title()
        if title in existing:
            continue
        store.add_document(
            title=title,
            content=path.read_text(encoding="utf-8"),
            source=f"sample_docs/{path.name}",
        )
        loaded += 1
    return loaded


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_sample_docs()
    yield


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    description=(
        "Local demo: document ingestion, hybrid keyword+semantic retrieval, "
        "cited answers with low-confidence refusal, rule-based ticket "
        "triage, and human-approved draft replies."
    ),
    lifespan=lifespan,
)


def _document_out(document: Document) -> DocumentOut:
    return DocumentOut(
        document_id=document.document_id,
        title=document.title,
        source=document.source,
        metadata=document.metadata,
        chunk_count=len(document.chunk_ids),
        created_at=document.created_at,
    )


def _draft_out(draft: Draft) -> DraftOut:
    return DraftOut(
        draft_id=draft.draft_id,
        subject=draft.subject,
        body=draft.body,
        reply_text=draft.reply_text,
        status=draft.status,
        category=draft.category,
        priority=draft.priority,
        escalate=draft.escalate,
        citations=draft.citations,
        confidence=draft.confidence,
        created_at=draft.created_at,
        decided_at=draft.decided_at,
        decision_note=draft.decision_note,
    )


# -- health ---------------------------------------------------------------
@app.get("/health", tags=["meta"])
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "documents": len(store.documents),
        "chunks": len(store.chunks),
        "embedding_provider": settings.embedding_provider,
    }


# -- documents --------------------------------------------------------------
@app.post(
    "/documents",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
    dependencies=[Depends(require_role(Role.ADMIN))],
)
def ingest_document(payload: DocumentIngest) -> DocumentOut:
    try:
        document = store.add_document(
            title=payload.title,
            content=payload.content,
            source=payload.source,
            metadata=payload.metadata,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _document_out(document)


@app.post(
    "/documents/upload",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
    dependencies=[Depends(require_role(Role.ADMIN))],
)
async def upload_document(file: UploadFile = File(...)) -> DocumentOut:
    """Ingest a .txt/.md file upload."""
    if not (file.filename or "").lower().endswith((".txt", ".md", ".markdown")):
        raise HTTPException(
            status_code=415, detail="Only .txt and .md uploads are supported"
        )
    raw = await file.read()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="File must be UTF-8 text") from exc
    title = Path(file.filename).stem.replace("-", " ").replace("_", " ").title()
    try:
        document = store.add_document(
            title=title, content=content, source=f"upload/{file.filename}"
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _document_out(document)


@app.get(
    "/documents",
    response_model=list[DocumentOut],
    tags=["documents"],
    dependencies=[Depends(require_role(Role.VIEWER))],
)
def list_documents() -> list[DocumentOut]:
    return [_document_out(doc) for doc in store.documents.values()]


@app.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["documents"],
    dependencies=[Depends(require_role(Role.ADMIN))],
)
def delete_document(document_id: str) -> None:
    if not store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found")


# -- retrieval & answering ---------------------------------------------------
@app.post(
    "/search",
    response_model=list[SearchHit],
    tags=["retrieval"],
    dependencies=[Depends(require_role(Role.VIEWER))],
)
def search(payload: SearchRequest) -> list[SearchHit]:
    hits = hybrid_search(
        payload.query, store.all_chunks(), store.embedder, top_k=payload.top_k
    )
    return [
        SearchHit(
            chunk_id=h.chunk.chunk_id,
            document_id=h.chunk.document_id,
            title=h.chunk.title,
            source=h.chunk.source,
            text=h.chunk.text,
            keyword_score=h.keyword_score,
            semantic_score=h.semantic_score,
            fused_score=h.fused_score,
        )
        for h in hits
    ]


@app.post(
    "/answer",
    response_model=AnswerOut,
    tags=["retrieval"],
    dependencies=[Depends(require_role(Role.VIEWER))],
)
def answer(payload: AnswerRequest) -> AnswerOut:
    hits = hybrid_search(
        payload.query, store.all_chunks(), store.embedder, top_k=payload.top_k
    )
    result = answer_query(payload.query, hits, settings.confidence_threshold)
    return AnswerOut(
        answer=result.answer,
        citations=result.citations,
        confidence=result.confidence,
        refused=result.refused,
    )


# -- ticket triage -------------------------------------------------------------
@app.post(
    "/tickets/classify",
    response_model=TriageOut,
    tags=["tickets"],
    dependencies=[Depends(require_role(Role.AGENT))],
)
def classify(payload: TicketRequest) -> TriageOut:
    result = classify_ticket(payload.subject, payload.body)
    return TriageOut(
        category=result.category,
        category_scores=result.category_scores,
        priority=result.priority,
        escalate=result.escalate,
        reasons=result.reasons,
    )


# -- draft replies + human approval --------------------------------------------
@app.post(
    "/drafts",
    response_model=DraftOut,
    status_code=status.HTTP_201_CREATED,
    tags=["drafts"],
    dependencies=[Depends(require_role(Role.AGENT))],
)
def create_draft(payload: DraftCreate) -> DraftOut:
    triage = classify_ticket(payload.subject, payload.body)
    hits = hybrid_search(
        f"{payload.subject} {payload.body}",
        store.all_chunks(),
        store.embedder,
        top_k=payload.top_k,
    )
    reply_text, citations, confidence = draft_reply(
        payload.subject, payload.body, hits, settings.confidence_threshold
    )
    draft = store.add_draft(
        subject=payload.subject,
        body=payload.body,
        reply_text=reply_text,
        category=triage.category,
        priority=triage.priority,
        escalate=triage.escalate,
        citations=citations,
        confidence=confidence,
    )
    return _draft_out(draft)


@app.get(
    "/drafts",
    response_model=list[DraftOut],
    tags=["drafts"],
    dependencies=[Depends(require_role(Role.AGENT))],
)
def list_drafts(status_filter: str | None = None) -> list[DraftOut]:
    drafts = list(store.drafts.values())
    if status_filter:
        drafts = [d for d in drafts if d.status == status_filter]
    return [_draft_out(d) for d in drafts]


@app.get(
    "/drafts/{draft_id}",
    response_model=DraftOut,
    tags=["drafts"],
    dependencies=[Depends(require_role(Role.AGENT))],
)
def get_draft(draft_id: str) -> DraftOut:
    draft = store.drafts.get(draft_id)
    if draft is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    return _draft_out(draft)


def _decide(draft_id: str, decision: str, payload: DraftDecision) -> DraftOut:
    try:
        draft = store.decide_draft(
            draft_id,
            decision,
            note=payload.note,
            edited_text=payload.edited_text if decision == "approved" else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if draft is None:
        raise HTTPException(status_code=404, detail="Draft not found")
    return _draft_out(draft)


@app.post(
    "/drafts/{draft_id}/approve",
    response_model=DraftOut,
    tags=["drafts"],
    dependencies=[Depends(require_role(Role.ADMIN))],
)
def approve_draft(draft_id: str, payload: DraftDecision) -> DraftOut:
    """Human approval gate: only admins can approve a draft for sending."""
    return _decide(draft_id, "approved", payload)


@app.post(
    "/drafts/{draft_id}/reject",
    response_model=DraftOut,
    tags=["drafts"],
    dependencies=[Depends(require_role(Role.ADMIN))],
)
def reject_draft(draft_id: str, payload: DraftDecision) -> DraftOut:
    return _decide(draft_id, "rejected", payload)
