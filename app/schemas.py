"""Pydantic request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentIngest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    content: str = Field(min_length=1)
    source: str = "api"
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentOut(BaseModel):
    document_id: str
    title: str
    source: str
    metadata: dict[str, Any]
    chunk_count: int
    created_at: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    source: str
    text: str
    keyword_score: float
    semantic_score: float
    fused_score: float


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    source: str
    snippet: str
    score: float


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AnswerOut(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float
    refused: bool


class TicketRequest(BaseModel):
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(min_length=1)


class TriageOut(BaseModel):
    category: str
    category_scores: dict[str, int]
    priority: str
    escalate: bool
    reasons: list[str]
    method: str = "rule-based keyword scoring (not a trained ML model)"


class DraftCreate(BaseModel):
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class DraftOut(BaseModel):
    draft_id: str
    subject: str
    body: str
    reply_text: str
    status: str
    category: str
    priority: str
    escalate: bool
    citations: list[Citation]
    confidence: float
    created_at: str
    decided_at: str | None = None
    decision_note: str | None = None


class DraftDecision(BaseModel):
    note: str | None = None
    edited_text: str | None = None
