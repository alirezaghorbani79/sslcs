"""Typed, cached, budgeted access to the teacher model."""

import hashlib
import json
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue, ValidationError

from sslcs.application.budget import BudgetMeter
from sslcs.application.json_schema import output_schema
from sslcs.ports.cache import CompletionCache
from sslcs.ports.llm import LLMError, TeacherBackend, TeacherCompletion, TeacherRequest, Usage


class TeacherOutputError(LLMError):
    """The teacher answered, but the answer does not validate against the requested model.

    Carries the raw output and the validation messages so a caller can ask for a repair.
    """

    def __init__(
        self, output_type: str, output: JsonValue, errors: list[str], usage: Usage | None = None
    ) -> None:
        summary = "; ".join(errors[:5]) + (" ..." if len(errors) > 5 else "")
        super().__init__(f"teacher output is not a valid {output_type}: {summary}")
        self.output = output
        self.errors = errors
        self.usage = usage or Usage()


@dataclass(frozen=True, slots=True)
class Structured[T: BaseModel]:
    value: T
    usage: Usage
    cached: bool
    model: str


def cache_key(model: str, request: TeacherRequest, schema: dict[str, JsonValue]) -> str:
    """Content hash of everything that determines the completion (the task label excluded)."""
    payload = {"model": model, "system": request.system, "prompt": request.prompt, "schema": schema}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def validation_messages(exc: ValidationError) -> list[str]:
    """One readable line per validation error (``location: message``)."""
    return [
        f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in exc.errors()
    ]


class Teacher:
    def __init__(
        self,
        backend: TeacherBackend,
        *,
        cache: CompletionCache | None = None,
        meter: BudgetMeter | None = None,
    ) -> None:
        self._backend = backend
        self._cache = cache
        self.meter = meter or BudgetMeter()

    @property
    def model_name(self) -> str:
        return self._backend.model_name

    def generate[T: BaseModel](
        self, request: TeacherRequest, output_type: type[T]
    ) -> Structured[T]:
        """Ask the teacher for an instance of ``output_type``.

        Raises ``TeacherOutputError`` if the answer does not validate (the raw answer is cached
        anyway, so retrying the same request costs nothing), ``BudgetExceededError`` if a limit
        is reached, and ``LLMError`` subclasses for backend failures.
        """
        schema = output_schema(output_type)
        key = cache_key(self._backend.model_name, request, schema)
        completion = self._cache.get(key) if self._cache is not None else None
        cached = completion is not None
        if completion is None:
            self.meter.check()
            completion = self._backend.complete(request, schema)
            if self._cache is not None:
                self._cache.put(key, completion)
        self.meter.record(request.task, completion.usage, cached=cached)
        return Structured(
            value=self._parse(completion, output_type),
            usage=completion.usage,
            cached=cached,
            model=completion.model,
        )

    @staticmethod
    def _parse[T: BaseModel](completion: TeacherCompletion, output_type: type[T]) -> T:
        try:
            return output_type.model_validate(completion.output)
        except ValidationError as exc:
            raise TeacherOutputError(
                output_type.__name__,
                completion.output,
                validation_messages(exc),
                completion.usage,
            ) from exc
