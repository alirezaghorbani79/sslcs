"""Pattern checks on agent and customer messages.

Detects a change reported as done, an announced lookup, a plain yes, a confirmation question and a
closing line. A reported change is checked against the account-changing calls that succeeded: a
cancellation needs a cancel call, a return a return call, a general "processed" any change.
"""

import re
from collections.abc import Collection
from typing import Final

_CLAIM: Final = re.compile(
    r"\b(?:has|have) (?:now |already |also )?been (?:successfully |now )?(\w+)"
    r"|\bI(?:'ve| have) (?:now |already |also |successfully |gone ahead and )*(\w+)"
    r"|\bsuccessfully (\w+)"
    r"|\bgone ahead and (\w+)"
    r"|\b(?:is|are) now (\w+)",
    re.IGNORECASE,
)
_SPECIFIC: Final = {
    "cancelled": "cancel",
    "canceled": "cancel",
    "returned": "return",
    "exchanged": "exchange",
    "swapped": "exchange",
    "replaced": "exchange",
    "modified": "modify",
}
_GENERAL: Final = frozenset(
    {
        "processed",
        "completed",
        "initiated",
        "submitted",
        "executed",
        "finalized",
        "applied",
        "issued",
        "refunded",
        "updated",
        "changed",
        "set",
    }
)
ANY: Final = "change"
"""A general claim ("processed", "completed"): any account change backs it."""
_BACKED_BY: Final = {
    "cancel": ("cancel",),
    "return": ("return",),
    "exchange": ("exchange", "modify"),  # a pending order's items are swapped by "modify"
    "modify": ("modify", "exchange"),
}


def claimed(text: str) -> frozenset[str]:
    """The kinds of change ``text`` reports as done ("cancel", "return", ..., or ``ANY``)."""
    words = (w.lower() for match in _CLAIM.finditer(text) for w in match.groups() if w)
    kinds: set[str] = set()
    for word in words:
        if word in _SPECIFIC:
            kinds.add(_SPECIFIC[word])
        elif word in _GENERAL:
            kinds.add(ANY)
    return frozenset(kinds)


def unbacked(text: str, done: Collection[str]) -> list[str]:
    """Changes ``text`` reports as done that no succeeded account-changing tool in ``done`` made."""
    missing: list[str] = []
    for kind in sorted(claimed(text)):
        stems = _BACKED_BY.get(kind)
        backed = bool(done) if stems is None else any(s in t for t in done for s in stems)
        if not backed:
            missing.append(kind)
    return missing


_YES: Final = re.compile(
    r"^\W*(?:yes|yeah|yep|confirm(?:ed)?|i confirm|go ahead|please (?:do|proceed|go ahead)"
    r"|proceed)\b",
    re.IGNORECASE,
)
_HEDGE: Final = re.compile(r"\bbut\b|\?", re.IGNORECASE)
_ASKS: Final = re.compile(
    r"\b(?:confirm|proceed|go ahead|shall i|should i|would you like me to|do you want me to)\b",
    re.IGNORECASE,
)


def agrees(reply: str) -> bool:
    """The message says yes and nothing else; a "but" or a question disqualifies it."""
    return _YES.search(reply) is not None and _HEDGE.search(reply) is None


def asks_to_confirm(message: str) -> bool:
    """The agent's message asks the customer to confirm an action."""
    return "?" in message and _ASKS.search(message) is not None


_CLOSING: Final = re.compile(
    r"\b(?:is there anything else|anything else (?:i can|you need)|have a (?:great|nice|wonderful)"
    r" (?:day|evening|weekend)|glad (?:i|we) could help|take care)\b",
    re.IGNORECASE,
)


def closes(message: str) -> bool:
    """The agent's message winds the conversation up ("Is there anything else ...?")."""
    return _CLOSING.search(message) is not None


_ANNOUNCE: Final = re.compile(
    r"\b(?:let me|i will|i'll|i am going to|i'm going to|allow me to)\s+"
    r"(?:now\s+|quickly\s+|first\s+|go ahead and\s+|proceed to\s+)*"
    r"(?:check|look|search|find|locate|pull|verify|fetch|retrieve|review)\w*",
    re.IGNORECASE,
)


def announces(message: str) -> bool:
    """The message announces a lookup ("Let me check your orders.") without asking anything."""
    return _ANNOUNCE.search(message) is not None and not message.rstrip().endswith("?")
