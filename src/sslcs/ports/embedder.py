"""Sentence-embedding port used for skill routing."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

type Vectors = NDArray[np.float32]
"""Shape ``(n, dimension)``; rows are L2-normalised so a dot product is cosine similarity."""


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed items to be retrieved (skill descriptions)."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed search queries (tickets); may apply a model-specific query instruction."""
        ...
