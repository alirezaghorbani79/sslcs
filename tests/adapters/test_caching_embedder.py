import numpy as np

from sslcs.adapters.embed.caching import CachingEmbedder
from tests.fakes import KeywordEmbedder


def test_vectors_are_reused_and_identical_to_the_inner_embedder() -> None:
    inner = KeywordEmbedder(["refund", "cancel"])
    cached = CachingEmbedder(inner)
    assert (cached.model_name, cached.dimension) == ("keyword", 3)
    first = cached.embed_documents(["refund", "cancel", "refund"])
    np.testing.assert_allclose(first, inner.embed_documents(["refund", "cancel", "refund"]))
    calls = inner.document_calls
    again = cached.embed_documents(["cancel", "refund"])
    assert inner.document_calls == calls  # nothing new to embed
    np.testing.assert_allclose(again, first[[1, 0]])
    cached.embed_documents(["cancel", "new refund"])
    assert inner.document_calls == calls + 1


def test_queries_are_cached_separately_and_empty_input_works() -> None:
    inner = KeywordEmbedder(["refund"])
    cached = CachingEmbedder(inner)
    cached.embed_documents(["refund"])
    cached.embed_queries(["refund"])
    assert (inner.document_calls, inner.query_calls) == (1, 1)
    assert cached.embed_queries([]).shape == (0, 2)
