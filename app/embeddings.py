"""Embedding providers.

Default: a local, deterministic hashing embedder (signed feature hashing
over tokens with log term-frequency weighting, L2-normalised). It needs no
API key and no model download, which makes the demo fully offline and the
tests reproducible. Its limitation is honest: it only matches shared
vocabulary, it does not understand synonyms the way a trained embedding
model does.

Optional: an OpenAI-compatible provider (any ``/v1/embeddings`` endpoint)
selected with ``EMBEDDING_PROVIDER=openai`` plus ``OPENAI_API_KEY``. It is
implemented with the standard library only and is not exercised by tests.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from collections import Counter
from typing import Protocol

from app.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from how i in is it my of on or that the "
    "this to was what when where which who why will with you your do does "
    "can could should would me we our they them he she his her".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Deterministic signed-hashing TF embedder (local fallback)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token, count in Counter(tokenize(text)).items():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]


class OpenAICompatibleEmbedder:
    """Embeddings via an OpenAI-compatible HTTP API (opt-in stub).

    Requires ``OPENAI_API_KEY``; raises at construction time without one so
    misconfiguration fails loudly instead of silently degrading.
    """

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY to be set"
            )
        self._settings = settings
        self.dim = 0  # determined by the provider's first response

    def embed(self, text: str) -> list[float]:
        payload = json.dumps(
            {"model": self._settings.openai_embedding_model, "input": text}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self._settings.openai_base_url}/embeddings",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._settings.openai_api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
        vector = [float(v) for v in body["data"][0]["embedding"]]
        self.dim = len(vector)
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector] if norm else vector


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "openai":
        return OpenAICompatibleEmbedder(settings)
    return HashingEmbedder(dim=settings.embedding_dim)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity; inputs from our embedders are unit-normalised,
    but compute the full formula so unnormalised vectors still work."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
