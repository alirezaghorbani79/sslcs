"""Typed condition AST and its deterministic evaluator.

Conditions guard transitions, invariants and escalation rules and are evaluated in code over the
execution bindings, independent of the model. Only ``NLPredicate`` nodes are delegated to a judge
callback.

Evaluation uses three-valued (Kleene) logic: a comparison over an unbound variable is ``UNKNOWN``
rather than false, so callers decide how to treat missing information.
"""

from collections.abc import Callable, Iterator, Mapping
from enum import Enum, StrEnum
from typing import Annotated, Literal, TypeGuard, cast

from pydantic import Field, JsonValue

from sslcs.domain.base import Frozen
from sslcs.domain.ids import VAR_PATH, VarName, var_root

type Scalar = str | int | float | bool | None


class Var(Frozen):
    kind: Literal["var"] = "var"
    path: Annotated[str, VAR_PATH]


class Const(Frozen):
    kind: Literal["const"] = "const"
    value: Scalar | tuple[Scalar, ...]


type Operand = Annotated[Var | Const, Field(discriminator="kind")]


class CompareOp(StrEnum):
    EQ = "=="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="
    IN = "in"
    NOT_IN = "not in"
    CONTAINS = "contains"


class Always(Frozen):
    """Unconditionally true; used as the fallback transition."""

    kind: Literal["always"] = "always"


class Compare(Frozen):
    kind: Literal["compare"] = "compare"
    op: CompareOp
    left: Operand
    right: Operand


class Exists(Frozen):
    """True iff the variable is bound to a non-null value. Never ``UNKNOWN``."""

    kind: Literal["exists"] = "exists"
    path: Annotated[str, VAR_PATH]


class NLPredicate(Frozen):
    """A natural-language judgement delegated to the model at runtime."""

    kind: Literal["nl"] = "nl"
    text: Annotated[str, Field(min_length=1)]


class Not(Frozen):
    kind: Literal["not"] = "not"
    arg: "Condition"


class And(Frozen):
    kind: Literal["and"] = "and"
    args: Annotated[tuple["Condition", ...], Field(min_length=2)]


class Or(Frozen):
    kind: Literal["or"] = "or"
    args: Annotated[tuple["Condition", ...], Field(min_length=2)]


type Condition = Annotated[
    Always | Compare | Exists | NLPredicate | Not | And | Or,
    Field(discriminator="kind"),
]

for _model in (Not, And, Or):
    _model.model_rebuild()


class Truth(Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"

    @staticmethod
    def of(value: bool) -> "Truth":
        return Truth.TRUE if value else Truth.FALSE

    def negate(self) -> "Truth":
        match self:
            case Truth.TRUE:
                return Truth.FALSE
            case Truth.FALSE:
                return Truth.TRUE
            case Truth.UNKNOWN:
                return Truth.UNKNOWN


type Bindings = Mapping[str, JsonValue]
type NLJudge = Callable[[str, Bindings], bool | None]
"""Judges a natural-language predicate; ``None`` means the judge could not decide."""


class _Missing:
    """Sentinel for an unbound variable (distinct from a variable bound to ``null``)."""


_MISSING = _Missing()

type _Resolved = JsonValue | tuple[Scalar, ...] | _Missing


def resolve(path: str, bindings: Bindings) -> JsonValue | _Missing:
    """Look up a dotted variable path; ``_MISSING`` if any segment is absent."""
    head, *rest = path.split(".")
    if head not in bindings:
        return _MISSING
    current: JsonValue = bindings[head]
    for key in rest:
        if not isinstance(current, dict) or key not in current:
            return _MISSING
        current = current[key]
    return current


def is_missing(value: object) -> bool:
    return isinstance(value, _Missing)


def evaluate(condition: Condition, bindings: Bindings, nl_judge: NLJudge | None = None) -> Truth:
    """Evaluate ``condition`` over ``bindings`` with Kleene three-valued logic.

    Within ``and`` / ``or``, deterministic arguments run first, so the judge is only consulted when
    the outcome still depends on it.
    """
    match condition:
        case Always():
            return Truth.TRUE
        case Exists(path=path):
            value = resolve(path, bindings)
            return Truth.of(not is_missing(value) and value is not None)
        case NLPredicate(text=text):
            if nl_judge is None:
                return Truth.UNKNOWN
            verdict = nl_judge(text, bindings)
            return Truth.UNKNOWN if verdict is None else Truth.of(verdict)
        case Not(arg=arg):
            return evaluate(arg, bindings, nl_judge).negate()
        case And(args=args):
            return _evaluate_junction(args, bindings, nl_judge, short_circuit=Truth.FALSE)
        case Or(args=args):
            return _evaluate_junction(args, bindings, nl_judge, short_circuit=Truth.TRUE)
        case Compare(op=op, left=left, right=right):
            return _compare(op, _operand_value(left, bindings), _operand_value(right, bindings))


def _evaluate_junction(
    args: tuple[Condition, ...],
    bindings: Bindings,
    nl_judge: NLJudge | None,
    *,
    short_circuit: Truth,
) -> Truth:
    ordered = sorted(args, key=uses_nl)  # deterministic (False) before NL (True); stable
    saw_unknown = False
    for arg in ordered:
        result = evaluate(arg, bindings, nl_judge)
        if result is short_circuit:
            return short_circuit
        if result is Truth.UNKNOWN:
            saw_unknown = True
    return Truth.UNKNOWN if saw_unknown else short_circuit.negate()


def _operand_value(operand: Var | Const, bindings: Bindings) -> _Resolved:
    match operand:
        case Var(path=path):
            return resolve(path, bindings)
        case Const(value=value):
            return value


def _is_number(value: object) -> TypeGuard[float]:
    """Int or float, but not bool (``True == 1`` must not make a flag compare as a number)."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _as_sequence(value: object) -> list[object] | None:
    if isinstance(value, list | tuple):
        return list(cast("list[object] | tuple[object, ...]", value))
    return None


def _equal(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    seq_a, seq_b = _as_sequence(a), _as_sequence(b)
    if seq_a is not None and seq_b is not None:
        return len(seq_a) == len(seq_b) and all(map(_equal, seq_a, seq_b))
    return a == b


def _membership(item: object, container: object) -> Truth:
    seq = _as_sequence(container)
    if seq is not None:
        return Truth.of(any(_equal(item, x) for x in seq))
    if isinstance(item, str) and isinstance(container, str):
        return Truth.of(item in container)
    return Truth.UNKNOWN


def _ordered[T: (float, str)](op: CompareOp, a: T, b: T) -> bool:
    match op:
        case CompareOp.LT:
            return a < b
        case CompareOp.LE:
            return a <= b
        case CompareOp.GT:
            return a > b
        case _:
            return a >= b


def _order(op: CompareOp, a: object, b: object) -> Truth:
    """Numbers compare with numbers, strings with strings (e.g. ISO dates); else UNKNOWN."""
    if _is_number(a) and _is_number(b):
        return Truth.of(_ordered(op, a, b))
    if isinstance(a, str) and isinstance(b, str):
        return Truth.of(_ordered(op, a, b))
    return Truth.UNKNOWN


def _compare(op: CompareOp, left: _Resolved, right: _Resolved) -> Truth:
    if is_missing(left) or is_missing(right):
        return Truth.UNKNOWN
    match op:
        case CompareOp.EQ:
            return Truth.of(_equal(left, right))
        case CompareOp.NE:
            return Truth.of(not _equal(left, right))
        case CompareOp.LT | CompareOp.LE | CompareOp.GT | CompareOp.GE:
            return _order(op, left, right)
        case CompareOp.IN:
            return _membership(left, right)
        case CompareOp.NOT_IN:
            return _membership(left, right).negate()
        case CompareOp.CONTAINS:
            return _membership(right, left)


def walk(condition: Condition) -> Iterator[Condition]:
    """Yield every node of the condition tree (pre-order)."""
    yield condition
    match condition:
        case Not(arg=arg):
            yield from walk(arg)
        case And(args=args) | Or(args=args):
            for arg in args:
                yield from walk(arg)
        case _:
            pass


def referenced_variables(condition: Condition) -> frozenset[VarName]:
    """Root binding names the condition reads (``$order.total`` contributes ``order``)."""
    names: set[VarName] = set()
    for node in walk(condition):
        match node:
            case Exists(path=path):
                names.add(var_root(path))
            case Compare(left=left, right=right):
                names.update(var_root(o.path) for o in (left, right) if isinstance(o, Var))
            case _:
                pass
    return frozenset(names)


def uses_nl(condition: Condition) -> bool:
    return any(isinstance(node, NLPredicate) for node in walk(condition))
