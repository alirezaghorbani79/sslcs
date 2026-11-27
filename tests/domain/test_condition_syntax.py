import pytest
from hypothesis import given
from hypothesis import strategies as st

from sslcs.domain.condition_syntax import ConditionSyntaxError, parse_condition, render_condition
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

A = Compare(op=CompareOp.EQ, left=Var(path="a"), right=Const(value=1))
B = Compare(op=CompareOp.EQ, left=Var(path="b"), right=Const(value=2))
C = Compare(op=CompareOp.EQ, left=Var(path="c"), right=Const(value=3))


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("$a == 1", A),
        ("  $a==1  ", A),
        ("$a == 1 or $b == 2 and $c == 3", Or(args=(A, And(args=(B, C))))),
        ("($a == 1 or $b == 2) and $c == 3", And(args=(Or(args=(A, B)), C))),
        ("not $a == 1 and $b == 2", And(args=(Not(arg=A), B))),
        ("not ($a == 1 and $b == 2)", Not(arg=And(args=(A, B)))),
        ("not not $a == 1", Not(arg=Not(arg=A))),
        ("$a == 1 and $b == 2 and $c == 3", And(args=(A, B, C))),
        ("always", Always()),
        ("exists($order.id)", Exists(path="order.id")),
        ('nl("is \\"angry\\"")', NLPredicate(text='is "angry"')),
        (
            "$a not in [1, 2]",
            Compare(op=CompareOp.NOT_IN, left=Var(path="a"), right=Const(value=(1, 2))),
        ),
        (
            "not $a in []",
            Not(arg=Compare(op=CompareOp.IN, left=Var(path="a"), right=Const(value=()))),
        ),
        (
            '$tags contains "x"',
            Compare(op=CompareOp.CONTAINS, left=Var(path="tags"), right=Const(value="x")),
        ),
    ],
)
def test_parse(source: str, expected: Condition) -> None:
    assert parse_condition(source) == expected


@pytest.mark.parametrize(
    ("literal", "value"),
    [
        ("10", 10),
        ("-3", -3),
        ("1.5", 1.5),
        ("1e3", 1000.0),
        ("-2.5E-2", -0.025),
        ("true", True),
        ("false", False),
        ("null", None),
        ('"héllo\\n"', "héllo\n"),
    ],
)
def test_parse_literals(literal: str, value: Scalar) -> None:
    parsed = parse_condition(f"$x == {literal}")
    assert isinstance(parsed, Compare)
    assert isinstance(parsed.right, Const)
    assert parsed.right == Const(value=value)
    assert type(parsed.right.value) is type(value)


@pytest.mark.parametrize(
    "source",
    [
        "",
        "$a",
        "$a >",
        "$a == 1 extra",
        "($a == 1",
        "$a ~ 1",
        "exists(a)",
        "nl(1)",
        "$a == 1 and",
        '$a == "unterminated',
        "$a == [1, ]",
        "$a == [1 2]",
        "$a == nope",
        '$a == "bad \\q escape"',
    ],
)
def test_parse_errors(source: str) -> None:
    with pytest.raises(ConditionSyntaxError):
        parse_condition(source)


def test_error_reports_position() -> None:
    with pytest.raises(ConditionSyntaxError) as info:
        parse_condition("$a == 1 ~")
    assert info.value.position == 8
    assert "position 8" in str(info.value)


@pytest.mark.parametrize(
    ("condition", "text"),
    [
        (Or(args=(A, And(args=(B, C)))), "$a == 1 or $b == 2 and $c == 3"),
        (And(args=(Or(args=(A, B)), C)), "($a == 1 or $b == 2) and $c == 3"),
        (And(args=(And(args=(A, B)), C)), "($a == 1 and $b == 2) and $c == 3"),
        (Or(args=(Or(args=(A, B)), C)), "($a == 1 or $b == 2) or $c == 3"),
        (Not(arg=Or(args=(A, B))), "not ($a == 1 or $b == 2)"),
        (Compare(op=CompareOp.GE, left=Var(path="x"), right=Const(value=0.5)), "$x >= 0.5"),
        (
            Compare(op=CompareOp.IN, left=Const(value="a"), right=Const(value=("a", None))),
            '"a" in ["a", null]',
        ),
    ],
)
def test_render(condition: Condition, text: str) -> None:
    assert render_condition(condition) == text
    assert parse_condition(text) == condition


# render is the inverse of parse

_names = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,5}", fullmatch=True)
_paths = st.lists(_names, min_size=1, max_size=3).map(".".join)
_scalars: st.SearchStrategy[Scalar] = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=8),
)
_const_values: st.SearchStrategy[Scalar | tuple[Scalar, ...]] = st.one_of(
    _scalars, st.lists(_scalars, max_size=3).map(tuple)
)
_operands: st.SearchStrategy[Var | Const] = st.one_of(
    st.builds(Var, path=_paths), st.builds(Const, value=_const_values)
)
_leaves: st.SearchStrategy[Condition] = st.one_of(
    st.just(Always()),
    st.builds(Compare, op=st.sampled_from(CompareOp), left=_operands, right=_operands),
    st.builds(Exists, path=_paths),
    st.builds(NLPredicate, text=st.text(min_size=1, max_size=8)),
)


def _extend(children: st.SearchStrategy[Condition]) -> st.SearchStrategy[Condition]:
    groups = st.lists(children, min_size=2, max_size=3).map(tuple)
    return st.one_of(
        st.builds(Not, arg=children),
        st.builds(And, args=groups),
        st.builds(Or, args=groups),
    )


conditions: st.SearchStrategy[Condition] = st.recursive(_leaves, _extend, max_leaves=8)


@given(conditions)
def test_render_parse_roundtrip(condition: Condition) -> None:
    assert parse_condition(render_condition(condition)) == condition
