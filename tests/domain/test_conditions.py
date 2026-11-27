import pytest
from pydantic import JsonValue

from sslcs.domain.condition_syntax import parse_condition
from sslcs.domain.conditions import (
    Always,
    And,
    Bindings,
    Compare,
    CompareOp,
    Const,
    Not,
    Or,
    Truth,
    Var,
    evaluate,
    is_missing,
    referenced_variables,
    resolve,
    uses_nl,
    walk,
)

BINDINGS: dict[str, JsonValue] = {
    "order": {"total": 600, "status": "delivered", "items": ["a", "b"], "meta": {"x": 1}},
    "tier": "vip",
    "flag": True,
    "nothing": None,
    "count": 1,
}

T, F, U = Truth.TRUE, Truth.FALSE, Truth.UNKNOWN


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("always", T),
        ("not always", F),
        ("$order.total > 500", T),
        ("$order.total <= 500", F),
        ("$order.total >= 600", T),
        ("$order.total < 600.5", T),
        ("$order.meta.x == 1", T),
        ('$tier == "vip"', T),
        ('$tier != "vip"', F),
        ("$count == 1.0", T),
        ("$flag == true", T),
        ("$flag == 1", F),
        ("$count == true", F),
        ("$nothing == null", T),
        ('$order.items == ["a", "b"]', T),
        ('$order.items == ["a"]', F),
        ('$tier in ["gold", "vip"]', T),
        ('$tier not in ["gold", "vip"]', F),
        ('"vi" in $tier', T),
        ('$order.items contains "a"', T),
        ('$order.items contains "z"', F),
        ('$tier contains "ip"', T),
        ('"2026-01-02" > "2026-01-01"', T),
        ("exists($tier)", T),
        ("exists($order.meta.x)", T),
        ("exists($nothing)", F),
        ("exists($missing)", F),
        ("exists($tier.x)", F),
        # unknowns: missing variables and type mismatches
        ("$missing > 1", U),
        ("$order.missing == 1", U),
        ("$tier.x == 1", U),
        ("$tier > 5", U),
        ("$flag > 0", U),
        ("$count in 5", U),
        ("$count contains 1", U),
        ("$count not in 5", U),
        ("not $missing > 1", U),
        # Kleene logic
        ("$missing > 1 and $count == 2", F),
        ("$missing > 1 and $count == 1", U),
        ("$missing > 1 or $count == 1", T),
        ("$missing > 1 or $count == 2", U),
        ('$count == 1 and $tier == "vip"', T),
        ('$count == 2 or $tier == "gold"', F),
    ],
)
def test_evaluate(source: str, expected: Truth) -> None:
    assert evaluate(parse_condition(source), BINDINGS) is expected


def test_nl_predicate_without_judge_is_unknown() -> None:
    assert evaluate(parse_condition('nl("angry")'), BINDINGS) is U


@pytest.mark.parametrize(("verdict", "expected"), [(True, T), (False, F), (None, U)])
def test_nl_predicate_uses_judge(verdict: bool | None, expected: Truth) -> None:
    seen: list[tuple[str, Bindings]] = []

    def judge(text: str, bindings: Bindings) -> bool | None:
        seen.append((text, bindings))
        return verdict

    assert evaluate(parse_condition('nl("angry")'), BINDINGS, judge) is expected
    assert seen == [("angry", BINDINGS)]


@pytest.mark.parametrize(
    "source",
    ['nl("x") and $count == 2', 'nl("x") or $count == 1', 'not (nl("x") and $count == 2)'],
)
def test_judge_skipped_when_deterministic_part_decides(source: str) -> None:
    def judge(text: str, bindings: Bindings) -> bool | None:
        raise AssertionError("judge must not be called")

    assert evaluate(parse_condition(source), BINDINGS, judge) is not U


def test_judge_called_when_needed() -> None:
    calls: list[str] = []

    def judge(text: str, bindings: Bindings) -> bool | None:
        calls.append(text)
        return True

    assert evaluate(parse_condition('nl("x") and $count == 1'), BINDINGS, judge) is T
    assert calls == ["x"]


def test_truth_helpers() -> None:
    assert Truth.of(True) is T
    assert Truth.of(False) is F
    assert T.negate() is F
    assert F.negate() is T
    assert U.negate() is U


def test_resolve() -> None:
    assert resolve("order.total", BINDINGS) == 600
    assert resolve("nothing", BINDINGS) is None
    assert is_missing(resolve("order.total.x", BINDINGS))
    assert is_missing(resolve("ghost", BINDINGS))


def test_referenced_variables_and_walk() -> None:
    condition = parse_condition('$order.total > 1 and exists($tier) or $a == $b.c or nl("x")')
    assert referenced_variables(condition) == {"order", "tier", "a", "b"}
    assert uses_nl(condition)
    assert not uses_nl(parse_condition("$a == 1"))
    kinds = [node.kind for node in walk(condition)]
    assert kinds == ["or", "and", "compare", "exists", "compare", "nl"]


def test_ast_models_validate() -> None:
    compare = Compare(op=CompareOp.EQ, left=Var(path="a"), right=Const(value=1))
    assert Not(arg=compare).arg == compare
    with pytest.raises(ValueError, match="at least 2"):
        And(args=(compare,))
    with pytest.raises(ValueError, match="at least 2"):
        Or(args=())
    with pytest.raises(ValueError, match="should match pattern"):
        Var(path="bad-name")
    assert And(args=(Always(), compare)).model_dump()["args"][0] == {"kind": "always"}


def test_walk_descends_into_not() -> None:
    condition = parse_condition("not exists($order.id)")
    assert [node.kind for node in walk(condition)] == ["not", "exists"]
    assert referenced_variables(condition) == {"order"}
