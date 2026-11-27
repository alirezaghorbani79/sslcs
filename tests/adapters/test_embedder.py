import numpy as np
import pytest

from sslcs.adapters.embed.sentence_transformer import (
    BGE_QUERY_INSTRUCTION,
    SentenceTransformerEmbedder,
)
from tests.fakes import FakeEncoder


def test_documents_and_queries() -> None:
    encoder = FakeEncoder(dimension=8)
    embedder = SentenceTransformerEmbedder("fake", encoder=encoder, batch_size=16)
    docs = embedder.embed_documents(["refund", "password"])
    queries = embedder.embed_queries(["money back"])
    assert docs.shape == (2, 8)
    assert queries.shape == (1, 8)
    assert docs.dtype == np.float32
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0)
    assert encoder.calls[0]["sentences"] == ["refund", "password"]
    assert encoder.calls[1]["sentences"] == [BGE_QUERY_INSTRUCTION + "money back"]
    assert encoder.calls[0]["normalize_embeddings"] is True
    assert encoder.calls[0]["batch_size"] == 16
    assert embedder.model_name == "fake"
    assert embedder.dimension == 8


def test_custom_query_instruction() -> None:
    encoder = FakeEncoder()
    SentenceTransformerEmbedder("fake", encoder=encoder, query_instruction="").embed_queries(["q"])
    assert encoder.calls[0]["sentences"] == ["q"]


def test_empty_input_skips_model() -> None:
    encoder = FakeEncoder(dimension=4)
    vectors = SentenceTransformerEmbedder("fake", encoder=encoder).embed_documents([])
    assert vectors.shape == (0, 4)
    assert encoder.calls == []


def test_unknown_dimension() -> None:
    embedder = SentenceTransformerEmbedder("fake", encoder=FakeEncoder(dimension=None))
    with pytest.raises(RuntimeError, match="does not report"):
        _ = embedder.dimension
