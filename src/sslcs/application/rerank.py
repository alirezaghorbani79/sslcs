"""Second routing stage: the local small model re-ranks close calls of the embedding router.

When the two best units are within ``margin`` of each other, the model reads the ticket and the
summaries of the ``candidates`` best units and picks one, which moves to the front. A malformed
answer, or a candidate without a summary, leaves the embedding ranking unchanged.
"""

import hashlib
import json
from collections.abc import Sequence
from typing import Annotated, Final, Protocol

from pydantic import Field, JsonValue

from sslcs.application.routing import Router, RouteResult
from sslcs.domain.base import Frozen
from sslcs.domain.ticket import Ticket
from sslcs.ports.cache import Choice, ChoiceStore
from sslcs.ports.llm import ChatModel, ChatOptions, Message, Usage

SYSTEM: Final = (
    "You route customer-support messages to the procedure that handles what the customer wants."
)


class RerankConfig(Frozen):
    candidates: Annotated[int, Field(ge=2, le=26)] = 3
    """How many of the embedding router's best units the model chooses from."""
    margin: Annotated[float, Field(ge=0)] = 0.06
    """Re-rank only if the best two embedding scores are closer than this."""


class Reranker(Protocol):
    calls: int
    """How many choices were requested so far (for cost reporting)."""

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        """Index of the summary that best handles ``text``; ``None`` if undecided."""
        ...


def _letter(index: int) -> str:
    return chr(ord("A") + index)


class LLMReranker:
    """Asks a chat model for one letter, constrained by a JSON schema enum."""

    def __init__(self, chat: ChatModel, options: ChatOptions | None = None) -> None:
        self._chat = chat
        self._options = (options or ChatOptions()).model_copy(update={"max_tokens": 32})
        self.calls = 0
        self.usage = Usage()

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        letters = [_letter(i) for i in range(len(summaries))]
        listing = "\n".join(f"{letter}. {s}" for letter, s in zip(letters, summaries, strict=True))
        schema: dict[str, JsonValue] = {
            "type": "object",
            "properties": {"procedure": {"type": "string", "enum": list[JsonValue](letters)}},
            "required": ["procedure"],
            "additionalProperties": False,
        }
        prompt = (
            f"Customer message: {text!r}\n\nProcedures:\n{listing}\n\n"
            "Which procedure handles this request? Answer with its letter."
        )
        response = self._chat.chat(
            [Message.system(SYSTEM), Message.user(prompt)],
            response_schema=schema,
            options=self._options,
        )
        self.calls += 1
        self.usage = self.usage + response.usage
        try:
            answer: JsonValue = json.loads(response.content)
        except json.JSONDecodeError:
            return None
        letter = answer.get("procedure") if isinstance(answer, dict) else None
        return letters.index(letter) if isinstance(letter, str) and letter in letters else None


def choice_key(model: str, text: str, summaries: Sequence[str]) -> str:
    payload = json.dumps([model, text, list(summaries)], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


class CachedReranker:
    """Stores every decision in a ``ChoiceStore``, keyed by model and exact question."""

    def __init__(self, inner: Reranker, store: ChoiceStore, model: str) -> None:
        self._inner = inner
        self._store = store
        self._model = model
        self.calls = 0
        """Choices requested (answered from the store or by the model)."""
        self.hits = 0
        """Choices answered from the store."""

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        self.calls += 1
        key = choice_key(self._model, text, summaries)
        stored = self._store.get(key)
        if stored is not None:
            self.hits += 1
            return stored.index
        index = self._inner.choose(text, summaries)
        self._store.put(key, Choice(index=index))
        return index


class RerankingRouter:
    """An embedding ``Router`` followed by a ``Reranker`` on close calls."""

    def __init__(self, router: Router, reranker: Reranker, config: RerankConfig | None = None):
        self._router = router
        self._reranker = reranker
        self._config = config or RerankConfig()
        self._summaries = {u.unit_id: u.summary for u in router.units}

    @property
    def unit_ids(self) -> list[str]:
        return self._router.unit_ids

    def _needs_rerank(self, result: RouteResult) -> bool:
        ranked = result.ranked
        return len(ranked) >= 2 and ranked[0].score - ranked[1].score < self._config.margin

    def rerank(self, ticket: Ticket, result: RouteResult) -> RouteResult:
        if not self._needs_rerank(result):
            return result
        candidates = result.ranked[: self._config.candidates]
        summaries = [self._summaries[c.unit_id] for c in candidates]
        if not all(summaries):
            return result
        choice = self._reranker.choose(ticket.text, summaries)
        if choice is None or choice == 0:
            return result
        chosen = result.ranked[choice]
        ranked = (chosen, *result.ranked[:choice], *result.ranked[choice + 1 :])
        return result.model_copy(update={"ranked": ranked, "reranked": True})

    def route(self, tickets: Sequence[Ticket]) -> list[RouteResult]:
        results = self._router.route(tickets)
        return [self.rerank(t, r) for t, r in zip(tickets, results, strict=True)]
