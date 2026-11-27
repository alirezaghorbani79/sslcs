"""Typed identifiers.

Each kind of identifier is its own ``NewType``. The ``ID`` / ``VAR`` constraints are attached to
model fields with ``Annotated`` to enforce the textual format.
"""

from typing import NewType

from pydantic import StringConstraints

SkillId = NewType("SkillId", str)
SceneId = NewType("SceneId", str)
StepId = NewType("StepId", str)
RuleId = NewType("RuleId", str)
ToolName = NewType("ToolName", str)
VarName = NewType("VarName", str)
TicketId = NewType("TicketId", str)
QueueName = NewType("QueueName", str)

ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_\-]{0,63}$"
VAR_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]{0,63}$"
VAR_PATH_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"

ID = StringConstraints(pattern=ID_PATTERN)
"""Format of skill / scene / step / rule / tool / queue identifiers."""

VAR = StringConstraints(pattern=VAR_PATTERN)
"""Format of a binding (variable) name."""

VAR_PATH = StringConstraints(pattern=VAR_PATH_PATTERN)
"""A variable reference, optionally with a dotted path into a nested value (``order.total``)."""

NON_EMPTY = StringConstraints(min_length=1, strip_whitespace=True)


def var_root(path: str) -> VarName:
    """Return the binding name a dotted variable path refers to (``order.total`` -> ``order``)."""
    return VarName(path.split(".", 1)[0])
