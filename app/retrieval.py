"""Hybrid retrieval: keyword (IDF-weighted overlap) + semantic (embedding
cosine), combined with weighted score fusion.

Both signals are computed over the in-memory chunk set, which is fine at
demo scale and keeps the ranking fully inspectable: every result carries
its keyword score, semantic score, and fused score.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.embeddings import Embedder, cosine_similarity, tokenize
from app.store import Chunk

SEMANTIC_WEIGHT = 0.6
KEYWORD_WEIGHT = 0.4


@dataclass
class ScoredChunk:
    chunk: Chunk
    keyword_score: float
    semantic_score: float
    fused_score: float


def _keyword_scores(query_tokens: list[str], chunks: list[Chunk]) -> list[float]:
    """IDF-weighted query-term coverage, normalised to [0, 1]."""
    if not query_tokens or not chunks:
        return [0.0] * len(chunks)
    doc_freq: Counter[str] = Counter()
    chunk_tokens: list[Counter[str]] = []
    for chunk in chunks:
        tokens = Counter(tokenize(f"{chunk.title} {chunk.text}"))
        chunk_tokens.append(tokens)
        doc_freq.update(tokens.keys())

    total = len(chunks)
    idf = {
        token: math.log(1.0 + total / (1.0 + doc_freq.get(token, 0)))
        for token in set(query_tokens)
    }
    max_possible = sum(idf[token] for token in set(query_tokens)) or 1.0

    scores: list[float] = []
    for tokens in chunk_tokens:
        matched = sum(
            idf[token] * (1.0 + math.log(tokens[token]))
            for token in set(query_tokens)
            if tokens.get(token)
        )
        scores.append(min(1.0, matched / max_possible))
    return scores


def hybrid_search(
    query: str, chunks: list[Chunk], embedder: Embedder, top_k: int = 5
) -> list[ScoredChunk]:
    """Return the top-k chunks by fused keyword+semantic score (> 0)."""
    if not chunks or not query.strip():
        return []
    query_embedding = embedder.embed(query)
    keyword_scores = _keyword_scores(tokenize(query), chunks)

    scored: list[ScoredChunk] = []
    for chunk, keyword_score in zip(chunks, keyword_scores):
        semantic = max(0.0, cosine_similarity(query_embedding, chunk.embedding))
        fused = SEMANTIC_WEIGHT * semantic + KEYWORD_WEIGHT * keyword_score
        if fused > 0:
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    keyword_score=round(keyword_score, 4),
                    semantic_score=round(semantic, 4),
                    fused_score=round(fused, 4),
                )
            )
    scored.sort(key=lambda s: s.fused_score, reverse=True)
    return scored[:top_k]
