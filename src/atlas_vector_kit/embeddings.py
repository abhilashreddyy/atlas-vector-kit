"""Embedding providers.

Real apps plug in OpenAI, Voyage AI, etc. For tests and the demo we use
FakeEmbeddings, which is deterministic and needs no API key.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol


class Embeddings(Protocol):
    """Anything that turns text into vectors."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FakeEmbeddings:
    """Bag-of-words hashing embeddings.

    Texts that share words get similar vectors, so search results are
    meaningful in tests. `calls` counts how many times the provider was hit,
    which stands in for network round trips to a real embedding API.
    """

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions
        self.calls = 0

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._embed(text)
