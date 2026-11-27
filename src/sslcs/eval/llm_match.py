"""LLM matching of tickets to knowledge units, as in Orchestration-Free's evaluator.

The model sees the units (id and description) and names the one that handles the ticket, or
``none``; a JSON schema restricts the answer to the listed ids. Scores are the utterance matching
ratio (UMR) and, with gold intents, an LLM-routed Coverage@1.
"""

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Final

from pydantic import JsonValue

from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.coverage import UnitIntent
from sslcs.ports.llm import ChatModel, ChatOptions, Message

NONE: Final = "none"
MAX_ANSWER_TOKENS: Final = 64
"""The answer is one handler id; the cap stops Qwen3 via Ollama from looping on constrained
output."""

SYSTEM: Final = (
    "You route customer-support messages. Given a customer message and a list of handlers, "
    "answer with the id of the handler that should deal with the message, or 'none' if no "
    "handler fits."
)


class MatchScores(Frozen):
    tickets: int
    umr: float
    """Share of tickets matched to any unit."""
    coverage_at_1: float
    """Share of tickets matched to a unit standing for their true intent (lenient mapping)."""


def match_prompt(ticket: str, units: Sequence[tuple[str, str]]) -> str:
    listing = "\n".join(f"- {unit_id}: {description}" for unit_id, description in units)
    return f"Customer message: {ticket!r}\n\nHandlers:\n{listing}\n\nWhich handler fits?"


def match_schema(units: Sequence[tuple[str, str]]) -> dict[str, JsonValue]:
    choices: list[JsonValue] = [unit_id for unit_id, _ in units]
    choices.append(NONE)
    return {
        "type": "object",
        "properties": {"handler": {"type": "string", "enum": choices}},
        "required": ["handler"],
        "additionalProperties": False,
    }


def llm_match(
    tickets: Sequence[Ticket],
    units: Sequence[tuple[str, str]],
    chat: ChatModel,
    options: ChatOptions | None = None,
    *,
    workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> dict[TicketId, str | None]:
    """The unit each ticket is matched to (``None`` = no match or an unusable answer).

    ``progress(done, total)`` is called after every ticket (from worker threads).
    """
    known = {unit_id for unit_id, _ in units}
    schema = match_schema(units)
    capped = (options or ChatOptions()).model_copy(update={"max_tokens": MAX_ANSWER_TOKENS})

    def one(ticket: Ticket) -> str | None:
        response = chat.chat(
            [Message.system(SYSTEM), Message.user(match_prompt(ticket.text, units))],
            response_schema=schema,
            options=capped,
        )
        try:
            answer: JsonValue = json.loads(response.content)
        except json.JSONDecodeError:
            return None
        handler = answer.get("handler") if isinstance(answer, dict) else None
        return handler if isinstance(handler, str) and handler in known else None

    lock = threading.Lock()
    done = 0

    def tracked(ticket: Ticket) -> str | None:
        nonlocal done
        result = one(ticket)
        if progress is not None:
            with lock:
                done += 1
                progress(done, len(tickets))
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        matched = list(pool.map(tracked, tickets))
    return {t.ticket_id: m for t, m in zip(tickets, matched, strict=True)}


def score_matches(
    matches: Mapping[TicketId, str | None],
    gold: Mapping[TicketId, str],
    unit_intents: Mapping[str, UnitIntent],
) -> MatchScores:
    scored = [t for t in matches if t in gold]
    if not scored:
        raise ValueError("no matched ticket has a gold label")
    matched = [t for t in scored if matches[t] is not None]
    correct = 0
    for ticket in matched:
        unit = matches[ticket]
        mapping = unit_intents.get(unit) if unit is not None else None
        if mapping is not None and gold[ticket] in mapping.intents:
            correct += 1
    return MatchScores(
        tickets=len(scored),
        umr=round(len(matched) / len(scored), 4),
        coverage_at_1=round(correct / len(scored), 4),
    )
