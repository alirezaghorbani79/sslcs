"""Structured answers the teacher returns while refining a library from operator feedback."""

from typing import Annotated

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.ids import NON_EMPTY

type Phrase = Annotated[str, NON_EMPTY]


class RoutingFix(Frozen):
    """How one skill's routing texts change so that misrouted tickets reach the right skill.

    Only the scheduling layer changes: new paraphrased intent examples pull tickets in, new
    negative keywords push tickets that belong elsewhere out. Steps and policy stay untouched.
    """

    add_intent_examples: Annotated[tuple[Phrase, ...], Field(max_length=6)] = ()
    add_negative_keywords: Annotated[tuple[Phrase, ...], Field(max_length=4)] = ()
    rationale: Annotated[str, NON_EMPTY]
