"""Key-value stores: teacher completions, and re-ranking decisions (runs can stop and resume)."""

from typing import Protocol

from sslcs.domain.base import Frozen
from sslcs.ports.llm import TeacherCompletion


class CompletionCache(Protocol):
    def get(self, key: str) -> TeacherCompletion | None: ...

    def put(self, key: str, completion: TeacherCompletion) -> None: ...


class Choice(Frozen):
    """A stored re-ranking decision (``index`` ``None``: the model was undecided)."""

    index: int | None


class ChoiceStore(Protocol):
    def get(self, key: str) -> Choice | None: ...

    def put(self, key: str, choice: Choice) -> None: ...
