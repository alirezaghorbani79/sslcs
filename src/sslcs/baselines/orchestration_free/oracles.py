"""The three oracles of Orchestration-Free flowchart construction.

psi (domain of a dialogue), phi (verb-initial intent descriptor of an utterance pair) and tau
(TOF node type of a new intent). The prompts paraphrase the original paper and notebooks.

Each oracle returns a small structured answer, so the same code runs on the teacher or on a local
chat model.
"""

import json
from collections.abc import Sequence
from typing import Annotated, Final, Protocol

from pydantic import BaseModel, Field, ValidationError

from sslcs.application.json_schema import output_schema
from sslcs.application.teacher import Teacher
from sslcs.baselines.orchestration_free.flowchart import NodeType
from sslcs.domain.base import Frozen
from sslcs.ports.llm import ChatModel, ChatOptions, LLMError, Message, TeacherRequest

MAX_ANSWER_TOKENS: Final = 128
"""Every oracle answer is one short phrase; the cap stops a runaway constrained generation."""

SYSTEM: Final = (
    "You help build a task-oriented flowchart of a customer-service domain from example "
    "dialogues. Answer precisely and concisely."
)


class DomainAnswer(Frozen):
    domain: Annotated[str, Field(min_length=1)]


class IntentAnswer(Frozen):
    intent: Annotated[str, Field(min_length=1, max_length=120)]


class NodeTypeAnswer(Frozen):
    node_type: NodeType


def domain_prompt(customer: str, agent: str, domains: Sequence[str]) -> str:
    return (
        f"Customer: {customer!r}\nAgent: {agent!r}\n\n"
        f"Which domain is this dialogue about? Choose exactly one of: {', '.join(domains)}."
    )


def intent_prompt(customer: str, agent: str, domain: str) -> str:
    return (
        f"Customer: {customer!r}\nAgent: {agent!r}\nDomain: {domain}\n\n"
        "Describe the abstract intent of this exchange as a short phrase that starts with a "
        "capitalised verb (for example 'Inquire price requirement of restaurant'). Describe the "
        "kind of request, not this customer's specific details."
    )


def node_type_prompt(intent: str, domain: str) -> str:
    return (
        f"Intent: {intent!r} in the {domain} domain.\n\n"
        "Which node type of a task-oriented flowchart represents it? start (initiates the task), "
        "prompt (requests input from the customer), action (performs an operation), decision "
        "(a condition, e.g. is the input valid?), output (delivers information or a "
        "confirmation), reflection (evaluates the state, e.g. are the goals met?), end "
        "(concludes the task)."
    )


class Oracle(Protocol):
    def ask[T: BaseModel](self, kind: str, prompt: str, output: type[T]) -> T:
        """Answer ``prompt`` with an instance of ``output``; ``kind`` labels the call."""
        ...


class TeacherOracle:
    """Oracle backed by the (cached, budgeted) teacher."""

    def __init__(self, teacher: Teacher) -> None:
        self._teacher = teacher

    def ask[T: BaseModel](self, kind: str, prompt: str, output: type[T]) -> T:
        request = TeacherRequest(task=f"of_{kind}", system=SYSTEM, prompt=prompt)
        return self._teacher.generate(request, output).value


class OracleError(LLMError):
    pass


class ChatOracle:
    """Oracle backed by a chat model with JSON-schema constrained output (e.g. local Qwen3)."""

    def __init__(self, chat: ChatModel, options: ChatOptions | None = None) -> None:
        self._chat = chat
        self._options = (options or ChatOptions()).model_copy(
            update={"max_tokens": MAX_ANSWER_TOKENS}
        )

    def ask[T: BaseModel](self, kind: str, prompt: str, output: type[T]) -> T:
        response = self._chat.chat(
            [Message.system(SYSTEM), Message.user(prompt)],
            response_schema=output_schema(output),
            options=self._options,
        )
        try:
            return output.model_validate(json.loads(response.content))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise OracleError(f"{kind} oracle returned {response.content[:200]!r}") from exc
