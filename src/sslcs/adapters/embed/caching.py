"""In-memory memoising wrapper around an ``Embedder``, for evaluating many libraries over the
same tickets in one process."""

from collections.abc import Sequence

import numpy as np

from sslcs.ports.embedder import Embedder, Vectors


class CachingEmbedder:
    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._documents: dict[str, Vectors] = {}
        self._queries: dict[str, Vectors] = {}

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def _embed(self, texts: Sequence[str], cache: dict[str, Vectors], *, query: bool) -> Vectors:
        missing = list(dict.fromkeys(t for t in texts if t not in cache))
        if missing:
            fresh = (
                self._inner.embed_queries(missing)
                if query
                else self._inner.embed_documents(missing)
            )
            for text, vector in zip(missing, fresh, strict=True):
                cache[text] = vector
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([cache[t] for t in texts]).astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        return self._embed(texts, self._documents, query=False)

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self._embed(texts, self._queries, query=True)
