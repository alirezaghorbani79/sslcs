"""In-memory test doubles for the ports (no network, deterministic)."""

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import JsonValue

from sslcs.ports.llm import (
    ChatOptions,
    ChatResponse,
    JsonSchema,
    Message,
    TeacherCompletion,
    TeacherRequest,
    ToolSpec,
    Usage,
)


@dataclass
class ChatCall:
    messages: list[Message]
    tools: list[ToolSpec]
    response_schema: JsonSchema | None
    options: ChatOptions | None


class FakeChat:
    """Returns scripted responses in order and records every call."""

    def __init__(self, responses: Sequence[ChatResponse], model: str = "fake-chat") -> None:
        self._responses = list(responses)
        self._model = model
        self.calls: list[ChatCall] = []

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        response_schema: JsonSchema | None = None,
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        self.calls.append(ChatCall(list(messages), list(tools), response_schema, options))
        if not self._responses:
            raise AssertionError("FakeChat has no scripted response left")
        return self._responses.pop(0)


class FakeTeacherBackend:
    """Returns scripted outputs in order and records requests."""

    def __init__(
        self,
        outputs: Sequence[JsonValue],
        *,
        model: str = "fake-teacher",
        usage: Usage | None = None,
    ) -> None:
        self._outputs = list(outputs)
        self._model = model
        self._usage = usage or Usage(input_tokens=10, output_tokens=5, cost_usd=0.01)
        self.requests: list[tuple[TeacherRequest, JsonSchema]] = []

    @property
    def model_name(self) -> str:
        return self._model

    def complete(self, request: TeacherRequest, schema: JsonSchema) -> TeacherCompletion:
        self.requests.append((request, schema))
        if not self._outputs:
            raise AssertionError("FakeTeacherBackend has no scripted output left")
        return TeacherCompletion(model=self._model, output=self._outputs.pop(0), usage=self._usage)


@dataclass
class MemoryCache:
    entries: dict[str, TeacherCompletion] = field(default_factory=dict[str, TeacherCompletion])

    def get(self, key: str) -> TeacherCompletion | None:
        return self.entries.get(key)

    def put(self, key: str, completion: TeacherCompletion) -> None:
        self.entries[key] = completion


class FakeEncoder:
    """Deterministic bag-of-characters encoder standing in for a SentenceTransformer."""

    def __init__(self, dimension: int | None = 8) -> None:
        self._dimension = dimension
        self.calls: list[dict[str, Any]] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Any:
        self.calls.append(
            {
                "sentences": sentences,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
                "show_progress_bar": show_progress_bar,
            }
        )
        dim = self._dimension or 8
        vectors = np.zeros((len(sentences), dim), dtype=np.float64)
        for row, text in enumerate(sentences):
            for ch in text:
                vectors[row, ord(ch) % dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def get_embedding_dimension(self) -> int | None:
        return self._dimension


class KeywordEmbedder:
    """Embeds text as normalised keyword counts (plus a constant bias dimension).

    Texts sharing a keyword are similar; texts without a shared keyword only share the bias, so
    routing behaviour in tests is fully predictable.
    """

    def __init__(self, vocabulary: Sequence[str]) -> None:
        self._vocabulary = [w.lower() for w in vocabulary]
        self.document_calls = 0
        self.query_calls = 0

    @property
    def model_name(self) -> str:
        return "keyword"

    @property
    def dimension(self) -> int:
        return len(self._vocabulary) + 1

    def _vector(self, text: str) -> list[float]:
        lowered = text.lower()
        return [float(lowered.count(w)) for w in self._vocabulary] + [0.2]

    def _embed(self, texts: Sequence[str]) -> Any:
        vectors = np.array([self._vector(t) for t in texts], dtype=np.float32).reshape(
            len(texts), self.dimension
        )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / np.where(norms == 0, 1, norms)).astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Any:
        self.document_calls += 1
        return self._embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> Any:
        self.query_calls += 1
        return self._embed(texts)


type Handler = Callable[[TeacherRequest, JsonSchema], JsonValue]


class FunctionTeacherBackend:
    """Teacher backend whose answers are computed by a handler (thread-safe, records requests)."""

    def __init__(self, handler: Handler, model: str = "fake-teacher") -> None:
        self._handler = handler
        self._model = model
        self._lock = threading.Lock()
        self.requests: list[TeacherRequest] = []

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def handler(self) -> Handler:
        return self._handler

    def complete(self, request: TeacherRequest, schema: JsonSchema) -> TeacherCompletion:
        with self._lock:
            self.requests.append(request)
        output = self._handler(request, schema)
        return TeacherCompletion(
            model=self._model, output=output, usage=Usage(input_tokens=1, output_tokens=1)
        )

    def tasks(self) -> list[str]:
        with self._lock:
            return [r.task for r in self.requests]


type ChatHandler = Callable[[Sequence[Message]], str]


class FunctionChat:
    """Chat model whose reply content is computed from the messages (thread-safe)."""

    def __init__(self, handler: ChatHandler, model: str = "fake-chat") -> None:
        self._handler = handler
        self._model = model
        self._lock = threading.Lock()
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        response_schema: JsonSchema | None = None,
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        with self._lock:
            self.calls += 1
        return ChatResponse(model=self._model, content=self._handler(messages))
