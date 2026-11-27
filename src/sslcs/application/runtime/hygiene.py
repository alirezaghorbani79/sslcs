"""Tool-call hygiene derived from the tools' own parameter documentation.

Identifier parameters are documented with an example ("such as '#W0000000'"). From that alone:
dropped symbols are restored when a value has the example's shape, copied examples are refused,
and identifier fields are checked for values never seen in the conversation, several identifiers
in one field, and an item exchanged for itself.
"""

import re
from collections.abc import Mapping, Set
from typing import Final

from pydantic import JsonValue

from sslcs.application.runtime.actor import apply_example_format

_EXAMPLES: Final = re.compile(r"'([^'\s]+)'")
_SUCH_AS: Final = re.compile(r"such as (.*)", re.IGNORECASE | re.DOTALL)


def examples(description: str) -> list[str]:
    """The quoted, space-free examples after "such as" in a parameter's description."""
    found = _SUCH_AS.search(description)
    quoted: list[str] = _EXAMPLES.findall(found.group(1)) if found else []
    return [q for q in quoted if any(c.isalnum() for c in q)]  # not "the '#' symbol"


def _strings(value: JsonValue) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    return []


def normalise(
    arguments: Mapping[str, JsonValue], descriptions: Mapping[str, str]
) -> dict[str, JsonValue]:
    """``arguments`` with every identifier in its documented form ("W2378156" -> "#W2378156")."""
    fixed: dict[str, JsonValue] = {}
    for name, value in arguments.items():
        description = descriptions.get(name, "")
        if isinstance(value, str):
            fixed[name] = apply_example_format(value, description)
        elif isinstance(value, list):
            fixed[name] = [
                apply_example_format(v, description) if isinstance(v, str) else v for v in value
            ]
        else:
            fixed[name] = value
    return fixed


def _looks_like_an_id(example: str) -> bool:
    """Ids and addresses, not ordinary values a customer may share with the example ("USA")."""
    return any(c.isdigit() for c in example) or "@" in example


def placeholders(
    arguments: Mapping[str, JsonValue], descriptions: Mapping[str, str]
) -> list[tuple[str, str]]:
    """(parameter, value) for every argument that copies an id-like documented example."""
    copied: list[tuple[str, str]] = []
    for name, value in arguments.items():
        documented = {e for e in examples(descriptions.get(name, "")) if _looks_like_an_id(e)}
        copied += [(name, v) for v in _strings(value) if v in documented]
    return copied


def identifiers(descriptions: Mapping[str, str]) -> frozenset[str]:
    """The parameters documented with an id-like example."""
    return frozenset(
        name
        for name, description in descriptions.items()
        if any(_looks_like_an_id(e) for e in examples(description))
    )


_TOKEN: Final = re.compile(r"[\w@.+#-]+")


def _key(value: str) -> str:
    return value.strip().strip(".").lstrip("#").lower()


def tokens(text: str) -> set[str]:
    """The words of ``text`` in the form identifiers are compared in ("#W123." -> "w123")."""
    return {_key(t) for t in _TOKEN.findall(text)}


def merged(
    arguments: Mapping[str, JsonValue], descriptions: Mapping[str, str]
) -> list[tuple[str, str]]:
    """(parameter, value) for every identifier field that holds several identifiers."""
    names = identifiers(descriptions)
    return [
        (name, v)
        for name, value in arguments.items()
        if name in names
        for v in _strings(value)
        if len(_TOKEN.findall(v)) > 1
    ]


def ungrounded(
    arguments: Mapping[str, JsonValue], descriptions: Mapping[str, str], seen: Set[str]
) -> list[tuple[str, str]]:
    """(parameter, value) for every identifier not in ``seen`` (``tokens`` of the conversation)."""
    names = identifiers(descriptions)
    return [
        (name, v)
        for name, value in arguments.items()
        if name in names
        for v in _strings(value)
        if v.strip() and _key(v) not in seen
    ]


def unchanged(arguments: Mapping[str, JsonValue]) -> list[str]:
    """Values a ``new_<name>`` list repeats from ``<name>`` at the same position."""
    same: list[str] = []
    for name, value in arguments.items():
        new = arguments.get(f"new_{name}")
        if isinstance(value, list) and isinstance(new, list):
            same += [
                str(old) for old, replacement in zip(value, new, strict=False) if old == replacement
            ]
    return same
