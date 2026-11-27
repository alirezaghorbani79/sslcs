"""Generate-then-repair: feed validation problems back to the teacher until the answer is valid.

The repair prompt always extends the *original* request with the previous answer and the full
list of problems, so a repair round is deterministic (and therefore cached) given its inputs.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, JsonValue

from sslcs.application.teacher import Teacher, TeacherOutputError
from sslcs.ports.llm import LLMError, TeacherRequest, Usage

type Check[T] = Callable[[T], list[str]]
"""Returns semantic problems with a structurally valid answer (empty list = accept)."""


@dataclass(frozen=True, slots=True)
class Attempt:
    """A rejected answer and why it was rejected."""

    output: JsonValue
    problems: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Repaired[T: BaseModel]:
    value: T
    rejected: tuple[Attempt, ...]
    """Answers rejected before the accepted one (empty if the first answer was valid)."""
    usage: Usage


class RepairFailedError(LLMError):
    def __init__(self, task: str, attempts: tuple[Attempt, ...], usage: Usage) -> None:
        last = attempts[-1].problems if attempts else ()
        super().__init__(
            f"{task}: still invalid after {len(attempts)} attempts; last problems: "
            + "; ".join(last[:5])
        )
        self.attempts = attempts
        self.usage = usage


def repair_request(
    original: TeacherRequest, output: JsonValue, problems: tuple[str, ...]
) -> TeacherRequest:
    listing = "\n".join(f"- {p}" for p in problems)
    previous = json.dumps(output, indent=1, ensure_ascii=False)
    prompt = (
        f"{original.prompt}\n\n"
        "## Your previous answer\n"
        f"```json\n{previous}\n```\n\n"
        "## Problems found by the validator\n"
        f"{listing}\n\n"
        "Return a corrected, complete answer that fixes every problem above. "
        "Keep everything that was already correct."
    )
    return TeacherRequest(task=f"{original.task}:repair", system=original.system, prompt=prompt)


def generate_with_repair[T: BaseModel](
    teacher: Teacher,
    request: TeacherRequest,
    output_type: type[T],
    *,
    check: Check[T] | None = None,
    max_repairs: int = 3,
) -> Repaired[T]:
    """Ask for ``output_type``; on schema or ``check`` problems, ask again up to ``max_repairs``."""
    attempts: list[Attempt] = []
    usage = Usage()
    current = request
    for _ in range(max_repairs + 1):
        try:
            answer = teacher.generate(current, output_type)
        except TeacherOutputError as exc:
            usage = usage + exc.usage
            output, problems = exc.output, tuple(exc.errors)
        else:
            usage = usage + answer.usage
            problems = tuple(check(answer.value)) if check is not None else ()
            if not problems:
                return Repaired(value=answer.value, rejected=tuple(attempts), usage=usage)
            output = answer.value.model_dump(mode="json")
        attempts.append(Attempt(output=output, problems=problems))
        current = repair_request(request, output, problems)
    raise RepairFailedError(request.task, tuple(attempts), usage)
