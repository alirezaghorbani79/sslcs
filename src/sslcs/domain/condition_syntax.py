"""Textual syntax for conditions, so skills stay readable and editable by non-engineers.

Grammar (lowest to highest precedence)::

    expr     := and_expr ("or" and_expr)*
    and_expr := not_expr ("and" not_expr)*
    not_expr := "not" not_expr | atom
    atom     := "(" expr ")" | "always" | "exists" "(" VAR ")" | "nl" "(" STRING ")"
              | operand OP operand
    OP       := "==" | "!=" | "<" | "<=" | ">" | ">=" | "in" | "not" "in" | "contains"
    operand  := VAR | NUMBER | STRING | "true" | "false" | "null" | "[" [scalar ("," scalar)*] "]"
    VAR      := "$" name ("." name)*

Examples: ``$order.total > 500``, ``$tier in ["gold", "vip"] and not exists($manager_approval)``,
``nl("the customer threatens legal action")``.

``render_condition`` produces a canonical form: ``parse_condition(render_condition(c)) == c``.
"""

import json
import re
from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema

from sslcs.domain.conditions import (
    Always,
    And,
    Compare,
    CompareOp,
    Condition,
    Const,
    Exists,
    NLPredicate,
    Not,
    Or,
    Scalar,
    Var,
)


class ConditionSyntaxError(ValueError):
    def __init__(self, message: str, source: str, position: int) -> None:
        super().__init__(f"{message} at position {position} in condition {source!r}")
        self.position = position


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str  # var | num | str | op | punct | word | end
    text: str
    position: int


_TOKEN_RE: Final = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<var>\$[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)
  | (?P<num>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<op>==|!=|<=|>=|<|>)
  | (?P<punct>[()\[\],])
  | (?P<word>[A-Za-z_]+)
    """,
    re.VERBOSE,
)

_SYMBOL_OPS: Final = {
    op.value: op
    for op in (CompareOp.EQ, CompareOp.NE, CompareOp.LT, CompareOp.LE, CompareOp.GT, CompareOp.GE)
}


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(source):
        match = _TOKEN_RE.match(source, position)
        if match is None or match.lastgroup is None:
            raise ConditionSyntaxError(
                f"unexpected character {source[position]!r}", source, position
            )
        if match.lastgroup != "ws":
            tokens.append(_Token(match.lastgroup, match.group(), position))
        position = match.end()
    tokens.append(_Token("end", "", len(source)))
    return tokens


class _Parser:
    def __init__(self, source: str) -> None:
        self._source = source
        self._tokens = _tokenize(source)
        self._index = 0

    def parse(self) -> Condition:
        condition = self._or()
        self._expect("end")
        return condition

    def _peek(self, offset: int = 0) -> _Token:
        return self._tokens[min(self._index + offset, len(self._tokens) - 1)]

    def _advance(self) -> _Token:
        token = self._peek()
        self._index += 1
        return token

    def _at_word(self, word: str, offset: int = 0) -> bool:
        token = self._peek(offset)
        return token.kind == "word" and token.text == word

    def _error(self, message: str, token: _Token | None = None) -> ConditionSyntaxError:
        token = token or self._peek()
        found = "end of input" if token.kind == "end" else repr(token.text)
        return ConditionSyntaxError(f"{message}, found {found}", self._source, token.position)

    def _expect(self, kind: str, text: str | None = None) -> _Token:
        token = self._peek()
        if token.kind != kind or (text is not None and token.text != text):
            raise self._error(f"expected {text or kind}")
        return self._advance()

    def _or(self) -> Condition:
        items = [self._and()]
        while self._at_word("or"):
            self._advance()
            items.append(self._and())
        return items[0] if len(items) == 1 else Or(args=tuple(items))

    def _and(self) -> Condition:
        items = [self._not()]
        while self._at_word("and"):
            self._advance()
            items.append(self._not())
        return items[0] if len(items) == 1 else And(args=tuple(items))

    def _not(self) -> Condition:
        if self._at_word("not"):
            self._advance()
            return Not(arg=self._not())
        return self._atom()

    def _atom(self) -> Condition:
        token = self._peek()
        if token.kind == "punct" and token.text == "(":
            self._advance()
            inner = self._or()
            self._expect("punct", ")")
            return inner
        if self._at_word("always"):
            self._advance()
            return Always()
        if self._at_word("exists"):
            self._advance()
            self._expect("punct", "(")
            path = self._expect("var").text[1:]
            self._expect("punct", ")")
            return Exists(path=path)
        if self._at_word("nl"):
            self._advance()
            self._expect("punct", "(")
            text = self._string(self._expect("str"))
            self._expect("punct", ")")
            return NLPredicate(text=text)
        left = self._operand()
        op = self._operator()
        right = self._operand()
        return Compare(op=op, left=left, right=right)

    def _operator(self) -> CompareOp:
        token = self._peek()
        if token.kind == "op":
            self._advance()
            return _SYMBOL_OPS[token.text]
        if self._at_word("in"):
            self._advance()
            return CompareOp.IN
        if self._at_word("not") and self._at_word("in", 1):
            self._advance()
            self._advance()
            return CompareOp.NOT_IN
        if self._at_word("contains"):
            self._advance()
            return CompareOp.CONTAINS
        raise self._error("expected a comparison operator")

    def _operand(self) -> Var | Const:
        token = self._peek()
        if token.kind == "var":
            self._advance()
            return Var(path=token.text[1:])
        if token.kind == "punct" and token.text == "[":
            self._advance()
            items: list[Scalar] = []
            if not (self._peek().kind == "punct" and self._peek().text == "]"):
                items.append(self._scalar())
                while self._peek().kind == "punct" and self._peek().text == ",":
                    self._advance()
                    items.append(self._scalar())
            self._expect("punct", "]")
            return Const(value=tuple(items))
        return Const(value=self._scalar())

    def _scalar(self) -> Scalar:
        token = self._advance()
        match token.kind:
            case "num":
                is_float = any(c in token.text for c in ".eE")
                return float(token.text) if is_float else int(token.text)
            case "str":
                return self._string(token)
            case "word" if token.text in ("true", "false", "null"):
                return {"true": True, "false": False, "null": None}[token.text]
            case _:
                raise self._error("expected a value", token)

    def _string(self, token: _Token) -> str:
        try:
            value: object = json.loads(token.text)
        except json.JSONDecodeError as exc:
            raise self._error(f"invalid string literal ({exc.msg})", token) from exc
        assert isinstance(value, str)
        return value


def parse_condition(source: str) -> Condition:
    """Parse the textual condition syntax into a typed AST. Raises ``ConditionSyntaxError``."""
    return _Parser(source).parse()


def _render_scalar(value: Scalar) -> str:
    match value:
        case None:
            return "null"
        case bool():
            return "true" if value else "false"
        case int():
            return str(value)
        case float():
            return repr(value)
        case str():
            return json.dumps(value)


def _render_operand(operand: Var | Const) -> str:
    match operand:
        case Var(path=path):
            return f"${path}"
        case Const(value=value):
            if isinstance(value, tuple):
                return "[" + ", ".join(_render_scalar(item) for item in value) + "]"
            return _render_scalar(value)


def _grouped(condition: Condition, parenthesize: tuple[type, ...]) -> str:
    text = render_condition(condition)
    return f"({text})" if isinstance(condition, parenthesize) else text


def render_condition(condition: Condition) -> str:
    """Render a condition in canonical textual form (inverse of ``parse_condition``)."""
    match condition:
        case Always():
            return "always"
        case Exists(path=path):
            return f"exists(${path})"
        case NLPredicate(text=text):
            return f"nl({json.dumps(text)})"
        case Compare(op=op, left=left, right=right):
            return f"{_render_operand(left)} {op.value} {_render_operand(right)}"
        case Not(arg=arg):
            return "not " + _grouped(arg, (And, Or))
        case And(args=args):
            return " and ".join(_grouped(arg, (And, Or)) for arg in args)
        case Or(args=args):
            return " or ".join(_grouped(arg, (Or,)) for arg in args)


def _coerce(value: object) -> object:
    return parse_condition(value) if isinstance(value, str) else value


CONDITION_SYNTAX_HELP: Final = (
    "Boolean condition over bindings. Variables are written $name or $name.field. "
    "Operators: == != < <= > >= in, not in, contains; combine with and / or / not and parentheses. "
    'Special forms: always, exists($var), nl("natural-language judgement"). '
    'Example: $order.total > 500 and $tier in ["gold", "vip"]'
)

type ConditionExpr = Annotated[
    Condition,
    BeforeValidator(_coerce),
    PlainSerializer(render_condition, return_type=str),
    WithJsonSchema({"type": "string", "description": CONDITION_SYNTAX_HELP}),
]
"""Model field type for a condition: accepts text or AST, serializes to canonical text."""
