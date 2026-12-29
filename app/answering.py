"""Grounded answer + draft-reply generation.

Extractive, not generative: answers are assembled from the most relevant
sentences of retrieved chunks, each backed by a citation. When retrieval
confidence is below the threshold the system refuses ("I don't know")
instead of guessing. An LLM could be slotted in behind this interface,
constrained to the same retrieved chunks and citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.embeddings import tokenize
from app.retrieval import ScoredChunk

REFUSAL = (
    "I don't know — I could not find anything in the knowledge base that "
    "confidently answers this. Please rephrase, or route this to a human "
    "support agent."
)


@dataclass
class AnswerResult:
    answer: str
    citations: list[dict[str, Any]]
    confidence: float
    refused: bool


def _citation(scored: ScoredChunk) -> dict[str, Any]:
    chunk = scored.chunk
    snippet = chunk.text.strip().replace("\n", " ")
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "title": chunk.title,
        "source": chunk.source,
        "snippet": snippet[:300],
        "score": scored.fused_score,
    }


def _best_sentences(query: str, scored: list[ScoredChunk], limit: int = 4) -> list[str]:
    query_tokens = set(tokenize(query))
    candidates: list[tuple[float, str]] = []
    for item in scored:
        body = "\n".join(
            line for line in item.chunk.text.splitlines()
            if not line.lstrip().startswith("#")
        )
        for sentence in re.split(r"(?<=[.!?])\s+", body.replace("\n", " ")):
            sentence = sentence.strip().lstrip("#- ").strip()
            if len(sentence) < 25:
                continue
            overlap = len(query_tokens & set(tokenize(sentence)))
            if overlap:
                candidates.append((overlap + item.fused_score, sentence))
    candidates.sort(key=lambda c: c[0], reverse=True)
    chosen: list[str] = []
    for _, sentence in candidates:
        if sentence not in chosen:
            chosen.append(sentence)
        if len(chosen) >= limit:
            break
    return chosen


def answer_query(
    query: str, scored: list[ScoredChunk], confidence_threshold: float
) -> AnswerResult:
    confidence = scored[0].fused_score if scored else 0.0
    if not scored or confidence < confidence_threshold:
        return AnswerResult(
            answer=REFUSAL, citations=[], confidence=round(confidence, 4),
            refused=True,
        )
    sentences = _best_sentences(query, scored)
    if not sentences:
        return AnswerResult(
            answer=REFUSAL, citations=[], confidence=round(confidence, 4),
            refused=True,
        )
    citations = [_citation(s) for s in scored[:3]]
    answer = " ".join(sentences)
    return AnswerResult(
        answer=answer, citations=citations,
        confidence=round(confidence, 4), refused=False,
    )


def draft_reply(
    subject: str, body: str, scored: list[ScoredChunk],
    confidence_threshold: float,
) -> tuple[str, list[dict[str, Any]], float]:
    """Draft a customer reply grounded in retrieved docs.

    Returns (reply_text, citations, confidence). Low-confidence drafts say
    so and ask for detail rather than inventing steps; every draft still
    requires human approval before it can be sent (see /drafts workflow).
    """
    query = f"{subject} {body}"
    result = answer_query(query, scored, confidence_threshold)
    if result.refused:
        reply = (
            "Hi there,\n\n"
            "Thanks for reaching out. I don't have a confirmed answer for "
            "this in our help centre yet, so I'm looking into it with the "
            "team rather than guessing. Could you share any extra detail "
            "(screenshots, timestamps, or the exact error message) that "
            "might help us reproduce it?\n\n"
            "We'll follow up as soon as we have verified next steps.\n\n"
            "Best regards,\nSupport Team"
        )
        return reply, [], result.confidence

    sources = ", ".join(
        f"[{i + 1}] {c['title']}" for i, c in enumerate(result.citations)
    )
    reply = (
        "Hi there,\n\n"
        "Thanks for contacting us. Based on our help centre, here's what "
        f"should help:\n\n{result.answer}\n\n"
        "If that doesn't resolve it, reply to this ticket with what you "
        "tried and we'll dig in further.\n\n"
        f"Sources: {sources}\n\n"
        "Best regards,\nSupport Team"
    )
    return reply, result.citations, result.confidence
