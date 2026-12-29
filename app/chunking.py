"""Text chunking for ingestion.

Strategy: split on blank lines (paragraphs / markdown sections), pack
paragraphs into chunks up to ``max_chars``, and hard-split any single
paragraph that is still too long, with a small character overlap so a fact
straddling a boundary survives in at least one chunk.
"""

from __future__ import annotations

import re


def chunk_text(text: str, max_chars: int = 800, overlap_chars: int = 100) -> list[str]:
    text = text.strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(paragraph, max_chars, overlap_chars))
        elif not current:
            current = paragraph
        elif len(current) + 2 + len(paragraph) <= max_chars:
            current = f"{current}\n\n{paragraph}"
        else:
            chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return chunks


def _hard_split(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    step = max(1, max_chars - overlap_chars)
    while start < len(text):
        end = start + max_chars
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start += step
    return pieces
