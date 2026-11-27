import pytest

from sslcs.application.routing import Route, RouteResult
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.skill import Skill
from sslcs.eval.coverage import (
    LENIENT_SHARE,
    UnitIntent,
    evaluate_coverage,
    map_skill_intents,
    map_unit_intents,
)
from tests.helpers import example_data


def _skill(skill_id: str, evidence: list[str]) -> Skill:
    data = example_data("authenticate_customer")
    data["skill_id"] = skill_id
    data["provenance"]["evidence"] = evidence
    return Skill.model_validate(data)


def test_lenient_share_is_fixed() -> None:
    assert LENIENT_SHARE == 0.30


def test_map_skill_intents() -> None:
    library = SkillLibrary(
        skills=(
            _skill("a", ["t1", "t2", "t3", "t9"]),  # x, x, y (+ unlabelled t9)
            _skill("b", ["t4"]),
            _skill("c", []),
            _skill("d", ["t1", "t2", "t3", "t5", "t6", "t7", "t8", "t10", "t11", "t12"]),
        )
    )
    gold = {TicketId(f"t{i}"): "x" for i in (1, 2, 5, 6, 7, 8, 10, 11)}
    gold |= {TicketId("t3"): "y", TicketId("t4"): "z", TicketId("t12"): "w"}
    mapping = map_skill_intents(library, gold)
    assert mapping["a"] == UnitIntent(
        unit_id=("a"), intent="x", intents=("x", "y"), purity=0.6667, evidence=3
    )
    assert mapping["b"].intents == ("z",)
    assert mapping["c"] == UnitIntent(
        unit_id=("c"), intent=None, intents=(), purity=0.0, evidence=0
    )
    # y and w are 10% each: below the lenient share
    assert mapping["d"].intents == ("x",)
    assert map_skill_intents(library, gold, share=0.1)["d"].intents == ("w", "x", "y")


def _route(ticket: str, *ranked: tuple[str, float]) -> RouteResult:
    return RouteResult(
        ticket_id=TicketId(ticket),
        ranked=tuple(Route(unit_id=(s), score=v) for s, v in ranked),
    )


def _intent(skill_id: str, intent: str | None, intents: tuple[str, ...]) -> UnitIntent:
    return UnitIntent(
        unit_id=(skill_id), intent=intent, intents=intents, purity=1, evidence=len(intents)
    )


INTENTS = {
    "a": _intent("a", "x", ("x", "v")),  # a covers two dataset intents
    "b": _intent("b", "y", ("y",)),
    "c": _intent("c", None, ()),
}


def test_evaluate_coverage_strict_and_lenient() -> None:
    routes = [
        _route("t1", ("a", 0.9), ("b", 0.2)),  # x: rank 1
        _route("t2", ("b", 0.9), ("a", 0.5)),  # x: rank 2
        _route("t3", ("a", 0.3), ("b", 0.2)),  # y: rank 2, below threshold
        _route("t4", ("c", 0.9), ("a", 0.1)),  # w: not covered at all
        _route("t5", ("a", 0.9), ("b", 0.1)),  # v: only the lenient mapping credits skill a
        _route("ignored", ("a", 0.9)),  # no gold label
    ]
    gold = {
        TicketId("t1"): "x",
        TicketId("t2"): "x",
        TicketId("t3"): "y",
        TicketId("t4"): "w",
        TicketId("t5"): "v",
    }
    report = evaluate_coverage(
        routes, gold, INTENTS, threshold=0.5, ks=(1, 2), all_intents=["v", "w", "x", "y", "z"]
    )
    assert report.tickets == 5
    assert report.unrouted_rate == 0.2
    assert (report.units, report.intents_total, report.lenient_share) == (3, 5, LENIENT_SHARE)

    strict = report.strict
    assert strict.coverage_at == {1: 0.2, 2: 0.6}
    assert strict.mrr == round((1 + 0.5 + 0.5 + 0 + 0) / 5, 4)
    assert (strict.intents_covered, strict.missing_intents) == (2, ("v", "w", "z"))
    assert strict.per_intent_coverage == {"v": 0.0, "w": 0.0, "x": 0.5, "y": 0.0}

    lenient = report.lenient
    assert lenient.coverage_at == {1: 0.4, 2: 0.8}
    assert lenient.mrr == round((1 + 0.5 + 0.5 + 0 + 1) / 5, 4)
    assert (lenient.intents_covered, lenient.missing_intents) == (3, ("w", "z"))
    assert lenient.per_intent_coverage["v"] == 1.0


def test_default_inventory_is_gold_intents() -> None:
    report = evaluate_coverage(
        [_route("t1", ("a", 0.9))], {TicketId("t1"): "x"}, INTENTS, threshold=0.5
    )
    assert report.intents_total == 1
    assert report.strict.missing_intents == ()


def test_unknown_skill_in_routes_counts_as_no_match() -> None:
    report = evaluate_coverage(
        [_route("t1", ("zz", 0.9), ("a", 0.8))], {TicketId("t1"): "x"}, INTENTS, threshold=0.5
    )
    assert report.strict.mrr == 0.5


def test_empty_mapping() -> None:
    report = evaluate_coverage([_route("t1")], {TicketId("t1"): "x"}, {}, threshold=0.5)
    assert report.strict.intents_covered == 0
    assert report.unrouted_rate == 1.0


def test_requires_labelled_tickets() -> None:
    with pytest.raises(ValueError, match="no routed ticket has a gold label"):
        evaluate_coverage([_route("t1", ("a", 1.0))], {}, INTENTS, threshold=0.5)


def test_map_unit_intents_from_evidence() -> None:
    gold = {TicketId("t1"): "x", TicketId("t2"): "y"}
    mapping = map_unit_intents(
        {"node_1": [TicketId("t1")], "node_2": [TicketId("t1"), TicketId("t2")]}, gold
    )
    assert mapping["node_1"].intents == ("x",)
    assert mapping["node_2"].intents == ("x", "y")
    assert mapping["node_2"].purity == 0.5
