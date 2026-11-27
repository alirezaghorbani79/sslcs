"""Operator-feedback loop: operator, proposer, regression gate and one full round."""

from collections.abc import Mapping, Sequence

import pytest

from sslcs.application.induction.pipeline import InductionConfig, InductionPipeline
from sslcs.application.refinement.gate import Evaluator, RegressionGate, compare
from sslcs.application.refinement.loop import FeedbackLoop, Operator
from sslcs.application.refinement.models import RoutingFix
from sslcs.application.refinement.operator import RoutingOperator, intent_owners
from sslcs.application.refinement.proposer import (
    apply_routing_fix,
    check_routing_fix,
    feedback_line,
    propose_new_skills,
    propose_rewrite,
    propose_routing_fix,
    sort_labels,
)
from sslcs.application.repair import RepairFailedError
from sslcs.application.routing import Route, RouteResult, SkillRouter, TicketRouter
from sslcs.application.teacher import Teacher
from sslcs.domain.feedback import BadResponse, FeedbackLabel, ToolError, WrongSkill, WrongStep
from sslcs.domain.ids import SkillId, StepId, TicketId, ToolName
from sslcs.domain.library import SkillLibrary
from sslcs.domain.patch import RetireSkill
from sslcs.domain.result import Ok
from sslcs.domain.skill import Origin
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.data import LabeledTicket
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

ITEMS = labeled_items()
GOLD: dict[TicketId, str] = {i.ticket.ticket_id: i.intent for i in ITEMS}
TICKETS: dict[TicketId, Ticket] = {i.ticket.ticket_id: i.ticket for i in ITEMS}
CONFIG = InductionConfig(route_threshold=0.8, merge_threshold=0.99, gap_rounds=0, workers=1)


def _by_intent(keyword: str) -> list[LabeledTicket]:
    return [i for i in ITEMS if keyword in i.intent.lower()]


def _induce(
    world: WorldTeacher, sample: Sequence[LabeledTicket]
) -> tuple[SkillLibrary, ToolCatalog]:
    pipeline = InductionPipeline(
        Teacher(FunctionTeacherBackend(world)), KeywordEmbedder(VOCABULARY), CONFIG
    )
    result = pipeline.run([i.ticket for i in sample], [])
    return result.library, result.catalog


def _router(library: SkillLibrary) -> TicketRouter:
    return SkillRouter(library.active(), KeywordEmbedder(VOCABULARY))


def _evaluator(cases: Sequence[LabeledTicket]) -> Evaluator:
    def evaluate(library: SkillLibrary) -> Mapping[TicketId, bool]:
        owners = intent_owners(library, GOLD)
        routes = _router(library).route([c.ticket for c in cases])
        return {
            r.ticket_id: r.top is not None and r.top.unit_id in owners.get(GOLD[r.ticket_id], [])
            for r in routes
        }

    return evaluate


@pytest.fixture
def without_password() -> tuple[SkillLibrary, ToolCatalog]:
    """A library induced from cancel and refund tickets only: password requests have no skill."""
    world = WorldTeacher()
    sample = _by_intent("cancel")[:6] + _by_intent("refund")[:6]
    return _induce(world, sample)


def _route(ticket: str, unit: str | None) -> RouteResult:
    ranked = () if unit is None else (Route(unit_id=unit, score=0.9),)
    return RouteResult(ticket_id=TicketId(ticket), ranked=ranked)


def test_operator_labels_only_errors_and_names_the_right_skill(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, _ = without_password
    owners = intent_owners(library, GOLD)
    cancel = _by_intent("cancel")[10].ticket.ticket_id
    refund = _by_intent("refund")[10].ticket.ticket_id
    password = _by_intent("password")[0].ticket.ticket_id
    assert owners[GOLD[cancel]] == ["cancel_order"]
    routes = [
        _route(cancel, "cancel_order"),  # correct
        _route(refund, "cancel_order"),  # wrong, right skill exists
        _route(password, "track_refund"),  # wrong, no skill handles it
        _route(_by_intent("password")[1].ticket.ticket_id, None),  # not routed at all
        _route("unknown-ticket", "cancel_order"),  # no gold: the operator cannot judge it
    ]
    labels = RoutingOperator(GOLD).label(routes, library)
    assert [(x.ticket_id, x.skill_id, x.expected_skill) for x in labels] == [
        (refund, "cancel_order", "track_refund"),
        (password, "track_refund", None),
        (_by_intent("password")[1].ticket.ticket_id, None, None),
    ]


def test_compare_counts_fixes_and_regressions() -> None:
    before = {TicketId("a"): True, TicketId("b"): True, TicketId("c"): False}
    after = {TicketId("a"): True, TicketId("b"): False, TicketId("c"): True, TicketId("x"): True}
    assert compare(before, after) == (2, 2, 1, 1)
    with pytest.raises(ValueError, match="share no cases"):
        compare(before, {TicketId("z"): True})
    with pytest.raises(ValueError, match="tolerance"):
        RegressionGate(lambda library: {}, tolerance=1.0)


def test_gate_rejects_a_library_that_breaks_correct_cases(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, _ = without_password
    cases = _by_intent("cancel")[20:25] + _by_intent("refund")[20:25]
    gate = RegressionGate(_evaluator(cases), tolerance=0.0)
    before = gate.evaluate(library)
    assert all(before.values())
    empty = SkillLibrary(skills=tuple(s for s in library.skills if s.skill_id != "track_refund"))
    decision, _ = gate.judge(before, empty)
    assert not decision.accepted
    assert (decision.broken, decision.regression_rate) == (5, 0.5)
    same, _ = gate.judge(before, library)
    assert same.accepted
    assert same.broken == 0


def test_sort_labels_by_what_must_change() -> None:
    t = list(TICKETS)
    labels: list[FeedbackLabel] = [
        WrongSkill(ticket_id=t[0], skill_id=SkillId("a"), expected_skill=SkillId("b")),
        WrongSkill(ticket_id=t[1], skill_id=None, expected_skill=None),
        WrongStep(ticket_id=t[2], skill_id=SkillId("a"), step_id=StepId("s1")),
        BadResponse(ticket_id=t[3], skill_id=None),  # no skill to fix: ignored
    ]
    work = sort_labels(labels, TICKETS)
    assert [(x.ticket_id, sent) for x, sent in work.incoming[SkillId("b")]] == [(t[0], "a")]
    assert [(x.ticket_id, owner) for x, owner in work.outgoing[SkillId("a")]] == [(t[0], "b")]
    assert [x.ticket_id for x in work.missing] == [t[1]]
    assert list(work.execution) == ["a"]
    assert work.skills_to_route == ["a", "b"]


def test_routing_fix_must_not_block_the_skills_own_messages(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, _ = without_password
    skill = library.get(SkillId("track_refund"))
    assert skill is not None
    bad = RoutingFix(add_negative_keywords=("refund",), rationale="r")
    assert check_routing_fix(bad, ["where is my refund"])
    fix = RoutingFix(
        add_intent_examples=("refund pls",), add_negative_keywords=("cancel my",), rationale="r"
    )
    assert check_routing_fix(fix, ["where is my refund"]) == []
    new_ticket = _by_intent("refund")[29].ticket
    fixed = apply_routing_fix(skill, fix, [new_ticket])
    assert fixed.version == skill.version + 1
    assert fixed.scheduling.intent_examples[-1] == "refund pls"
    assert fixed.scheduling.negative_keywords == ("cancel my",)
    assert new_ticket.ticket_id in fixed.provenance.evidence
    assert fixed.provenance.origin is Origin.REFINED
    assert (
        apply_routing_fix(fixed, fix, [new_ticket]).scheduling.intent_examples.count("refund pls")
        == 1
    )


def test_propose_routing_fix_repairs_a_blocking_keyword(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, _ = without_password
    skill = library.get(SkillId("track_refund"))
    assert skill is not None
    world = WorldTeacher()
    world.fix_bad_first = "refund"
    world.fix_negative_keywords = ["cancel my order"]
    backend = FunctionTeacherBackend(world)
    incoming = [(_by_intent("refund")[25].ticket, "cancel_order")]
    outgoing = [(_by_intent("cancel")[25].ticket, "cancel_order")]
    patch = propose_routing_fix(Teacher(backend), skill, incoming, outgoing)
    assert patch is not None
    assert patch.base_version == skill.version
    assert patch.new_skill.scheduling.negative_keywords == ("cancel my order",)
    assert backend.tasks() == ["routing_fix", "routing_fix:repair"]
    world.fix_bad_first = None
    world.fix_negative_keywords = []
    assert propose_routing_fix(Teacher(FunctionTeacherBackend(world)), skill, [], outgoing) is None


def test_new_skills_are_grouped_and_written_like_induction(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, catalog = without_password
    world = WorldTeacher()
    missing = [i.ticket for i in _by_intent("password")[:4]] + [_by_intent("refund")[28].ticket]
    proposals = propose_new_skills(
        Teacher(FunctionTeacherBackend(world)), missing, library, catalog
    )
    (added,) = proposals.added
    assert added.skill.skill_id == "reset_password"
    assert added.skill.provenance.origin is Origin.REFINED
    assert len(added.evidence) == 4
    (joined,) = proposals.joined  # the refund ticket belongs to an existing skill
    assert joined[0] == "track_refund"
    world.always_invalid = {"reset_password"}
    failed = propose_new_skills(Teacher(FunctionTeacherBackend(world)), missing, library, catalog)
    assert failed.added == ()
    assert failed.failed == ("reset_password",)


def test_rewrite_produces_the_next_version(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, catalog = without_password
    skill = library.get(SkillId("cancel_order"))
    assert skill is not None
    ticket = _by_intent("cancel")[27].ticket
    labels: list[FeedbackLabel] = [
        WrongStep(ticket_id=ticket.ticket_id, skill_id=skill.skill_id, step_id=StepId("look_up"))
    ]
    world = WorldTeacher()
    patch = propose_rewrite(
        Teacher(FunctionTeacherBackend(world)), skill, labels, TICKETS, catalog=catalog
    )
    assert patch.new_skill.version == skill.version + 1
    assert patch.new_skill.provenance.origin is Origin.REFINED
    assert ticket.ticket_id in patch.new_skill.provenance.evidence
    world.rewrite_invalid = True
    with pytest.raises(RepairFailedError):
        propose_rewrite(
            Teacher(FunctionTeacherBackend(world)), skill, labels, TICKETS, catalog=catalog
        )


def test_feedback_lines_describe_every_label_kind() -> None:
    t, s = TicketId("t"), SkillId("s")
    assert "Wrong step 'x'" in feedback_line(
        WrongStep(ticket_id=t, skill_id=s, step_id=StepId("x")), "m"
    )
    tool = ToolError(
        ticket_id=t, skill_id=s, step_id=StepId("x"), tool=ToolName("refund_api"), note="n"
    )
    assert "'refund_api'" in feedback_line(tool, "m")
    assert "Operator note: n" in feedback_line(tool, "m")
    assert "A better reply: 'b'" in feedback_line(
        BadResponse(ticket_id=t, skill_id=s, better_response="b"), "m"
    )
    assert "wrong skill" in feedback_line(WrongSkill(ticket_id=t, skill_id=s), "m")


def _loop(
    world: WorldTeacher,
    catalog: ToolCatalog,
    cases: Sequence[LabeledTicket],
    operator: Operator | None = None,
    tolerance: float = 0.0,
) -> tuple[FeedbackLoop, list[str]]:
    messages: list[str] = []
    loop = FeedbackLoop(
        Teacher(FunctionTeacherBackend(world)),
        _router,
        operator or RoutingOperator(GOLD),
        RegressionGate(_evaluator(cases), tolerance=tolerance),
        catalog=catalog,
        tickets=TICKETS,
        progress=messages.append,
    )
    return loop, messages


def test_a_round_adds_the_missing_skill_and_fixes_its_tickets(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, catalog = without_password
    cases = _by_intent("password")[20:25] + _by_intent("cancel")[20:25]
    loop, messages = _loop(WorldTeacher(), catalog, cases)
    batch = [i.ticket for i in _by_intent("password")[:5] + _by_intent("cancel")[6:9]]
    new_library, report = loop.run_round(1, library, batch)
    assert report.labels == 5  # the password tickets; the cancel tickets were right
    assert report.labels_by_kind == {"wrong_skill": 5}
    assert (report.proposed, report.accepted) == (report.proposed, report.proposed)
    assert report.skills_before + 1 == report.skills_after
    assert new_library.get(SkillId("reset_password")) is not None
    record = next(p for p in report.patches if p.kind == "new_skill")
    assert record.decision is not None
    assert (record.decision.fixed, record.decision.broken) == (5, 0)
    assert "round 1: 5 of 8 tickets labelled wrong" in messages
    gate = RegressionGate(_evaluator(cases))
    assert all(gate.evaluate(new_library).values())


class _Scripted:
    def __init__(self, labels: Sequence[FeedbackLabel]) -> None:
        self._labels = labels

    def label(
        self, routes: Sequence[RouteResult], library: SkillLibrary
    ) -> Sequence[FeedbackLabel]:
        return self._labels


def test_two_patches_to_one_skill_conflict_and_failures_are_recorded(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, catalog = without_password
    refund = _by_intent("refund")[26].ticket
    cancel = _by_intent("cancel")[26].ticket
    labels: list[FeedbackLabel] = [
        WrongSkill(
            ticket_id=refund.ticket_id,
            skill_id=SkillId("cancel_order"),
            expected_skill=SkillId("track_refund"),
        ),
        WrongStep(
            ticket_id=refund.ticket_id, skill_id=SkillId("track_refund"), step_id=StepId("look_up")
        ),
        ToolError(
            ticket_id=cancel.ticket_id,
            skill_id=SkillId("ghost"),
            step_id=StepId("x"),
            tool=ToolName("t"),
        ),
    ]
    cases = _by_intent("cancel")[20:25] + _by_intent("refund")[20:25]
    loop, _ = _loop(WorldTeacher(), catalog, cases, _Scripted(labels), tolerance=0.5)
    _, report = loop.run_round(2, library, [refund, cancel])
    kinds = [(p.kind, p.skill_id, p.accepted, p.reason) for p in report.patches]
    assert ("routing_fix", "track_refund", True, "accepted") in kinds
    assert ("rewrite", "track_refund", False, "version_conflict") in kinds
    world = WorldTeacher()
    world.rewrite_invalid = True
    world.fix_negative_keywords = ["refund"]  # would block the skill's own messages, every time
    failing, _ = _loop(world, catalog, cases, _Scripted(labels[:2]))
    _, failed = failing.run_round(3, library, [refund])
    # "refund" would block track_refund's own messages, so that fix fails; for cancel_order it is a
    # valid fix (it keeps refund requests out) and the gate accepts it
    assert failed.failed == ("routing_fix track_refund", "rewrite track_refund")
    assert [(p.kind, p.skill_id, p.accepted) for p in failed.patches] == [
        ("routing_fix", "cancel_order", True)
    ]


def test_the_gate_rejects_inside_a_round_and_retired_skills_are_skipped(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, catalog = without_password
    refund = _by_intent("refund")[26].ticket

    def only_the_original(candidate: SkillLibrary) -> Mapping[TicketId, bool]:
        return {refund.ticket_id: candidate is library}  # every change "breaks" the one case

    labels: list[FeedbackLabel] = [
        WrongSkill(
            ticket_id=refund.ticket_id,
            skill_id=SkillId("cancel_order"),
            expected_skill=SkillId("track_refund"),
        )
    ]
    loop = FeedbackLoop(
        Teacher(FunctionTeacherBackend(WorldTeacher())),
        _router,
        _Scripted(labels),
        RegressionGate(only_the_original, tolerance=0.0),
        catalog=catalog,
        tickets=TICKETS,
    )
    unchanged, report = loop.run_round(4, library, [refund])
    assert unchanged is library
    assert report.accepted == 0
    assert {p.reason for p in report.patches} == {"regression 1.000 > 0.0"}

    skill = library.get(SkillId("track_refund"))
    assert skill is not None
    retired = library.apply(
        RetireSkill(skill_id=skill.skill_id, base_version=skill.version, rationale="r")
    )
    assert isinstance(retired, Ok)
    step: list[FeedbackLabel] = [
        WrongStep(ticket_id=refund.ticket_id, skill_id=skill.skill_id, step_id=StepId("look_up"))
    ]
    skipped, _ = _loop(WorldTeacher(), catalog, [], _Scripted(step))
    _, nothing = skipped.run_round(5, retired.value, [refund])
    assert (nothing.proposed, nothing.failed) == (0, ())


def test_the_loop_keeps_tools_added_for_new_skills(
    without_password: tuple[SkillLibrary, ToolCatalog],
) -> None:
    library, catalog = without_password
    cases = _by_intent("password")[20:22]
    loop, _ = _loop(WorldTeacher(), catalog, cases)
    loop.run_round(1, library, [i.ticket for i in _by_intent("password")[:3]])
    assert "lookup_reset_password" in loop.catalog.names()
    assert "lookup_reset_password" not in catalog.names()
