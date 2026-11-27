"""``Embedder`` backed by a sentence-transformers model (default: BAAI/bge-small-en-v1.5)."""

from collections.abc import Sequence
from typing import Any, Final, Protocol, cast

import numpy as np

from sslcs.ports.embedder import Vectors

BGE_QUERY_INSTRUCTION: Final = "Represent this sentence for searching relevant passages: "
"""Query prefix recommended by BGE v1.5 for short-query -> passage retrieval."""


class _Encoder(Protocol):
    """The part of ``SentenceTransformer`` this adapter uses (lets tests inject a fake)."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Any: ...

    def get_embedding_dimension(self) -> int | None: ...


def _load(model_name: str, device: str | None) -> _Encoder:
    # heavy import (pulls in torch): only when a real model is needed
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    return cast(_Encoder, SentenceTransformer(model_name, device=device))


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str,
        *,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
        batch_size: int = 64,
        device: str | None = None,
        encoder: _Encoder | None = None,
    ) -> None:
        self._model_name = model_name
        self._query_instruction = query_instruction
        self._batch_size = batch_size
        self._encoder = encoder or _load(model_name, device)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        dimension = self._encoder.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"{self._model_name} does not report its embedding dimension")
        return dimension

    def _encode(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._encoder.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        return self._encode(texts)

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self._encode([self._query_instruction + t for t in texts])
