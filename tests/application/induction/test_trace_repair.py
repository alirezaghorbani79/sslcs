"""Trace-verified repair: classification, support, the check-gated repair loop."""

from typing import Any

import pytest
from pydantic import JsonValue

from sslcs.application.induction.models import SkillDraft
from sslcs.application.induction.prompts import TRACE_POLICY_NOTE, trace_repair_prompt
from sslcs.application.induction.steps import draft_to_skill
from sslcs.application.induction.trace_repair import (
    START,
    TRANSCRIPT_CHARS,
    DeviationGroup,
    Kind,
    Trace,
    blind_repair,
    classify,
    exactly,
    extra_groups,
    graphs_of,
    opened_skips,
    path_groups,
    repair_skill,
    reproduced,
    supported_groups,
)
from sslcs.application.routing import Route, RouteResult
from sslcs.application.teacher import Teacher
from sslcs.domain.condition_syntax import parse_condition
from sslcs.domain.ids import TicketId
from sslcs.domain.layers import Invariant, SideEffect
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from tests.application.induction.world import chain_draft, optional_last_draft
from tests.fakes import FakeTeacherBackend

CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": name, "description": "look something up", "kind": "read"}
            for name in ("t1", "t2", "t3", "t4")
        ]
    }
)
POLICY = "Always look the account up first."


def ids(*names: str) -> tuple[TicketId, ...]:
    return tuple(TicketId(n) for n in names)


def chain(*tools: str) -> dict[str, Any]:
    return chain_draft("a skill", list(tools), [])


def skill(skill_id: str, *tools: str) -> Skill:
    return draft_to_skill(SkillDraft.model_validate(chain(*tools)), skill_id, ())


def trace(number: int, *actions: str, transcript: str = "") -> Trace:
    return Trace(
        ticket=Ticket(ticket_id=TicketId(f"c{number}"), text=f"message {number}"),
        actions=actions,
        transcript=transcript or f"Customer: message {number}",
    )


def route(t: Trace, *order: str) -> RouteResult:
    return RouteResult(
        ticket_id=t.ticket.ticket_id,
        ranked=tuple(Route(unit_id=u, score=1.0 - k / 10) for k, u in enumerate(order)),
    )


def answer(*tools: str, refused: list[JsonValue] | None = None) -> JsonValue:
    return {"skill": chain(*tools), "refused": refused or []}


A, B = skill("a", "t1"), skill("b", "t2", "t3")
TRACES = [
    trace(1, "t1"),  # a reproduces it: conforms
    trace(2, "t2", "t3"),  # routed to a, but b reproduces it: a routing deviation
    trace(3, "t1", "t4"),  # nobody does; a comes closest: a procedure deviation
    trace(4),  # no action: not a trace
    trace(5, "t4"),  # nobody reproduces even the first action
    trace(6, "t1", "t4"),
]
ROUTES = [
    route(TRACES[0], "a", "b"),
    route(TRACES[1], "a", "b"),
    route(TRACES[2], "b", "a"),
    route(TRACES[3], "a", "b"),
    route(TRACES[4], "a", "b"),
    route(TRACES[5], "a", "b"),
]


def test_traces_are_classified_against_the_library() -> None:
    verdicts = {str(v.trace_id): v for v in classify(TRACES, ROUTES, graphs_of([A, B]))}
    assert sorted(verdicts) == ["c1", "c2", "c3", "c5", "c6"]
    assert (verdicts["c1"].kind, verdicts["c1"].target) == (Kind.CONFORMS, "a")
    assert (verdicts["c2"].kind, verdicts["c2"].routed, verdicts["c2"].target) == (
        Kind.ROUTING,
        "a",
        "b",
    )
    c3 = verdicts["c3"]
    assert (c3.kind, c3.routed, c3.target, c3.reproduced) == (Kind.PROCEDURE, "b", "a", 1)
    assert (c3.missing, c3.after) == ("t4", "t1")
    c5 = verdicts["c5"]  # a tie at zero: the better-routed skill is the target
    assert (c5.target, c5.missing, c5.after) == ("a", "t4", START)


def test_only_deviations_with_enough_support_are_repaired() -> None:
    verdicts = classify(TRACES, ROUTES, graphs_of([A, B]))
    groups = supported_groups(verdicts, min_traces=2, min_share=0.3)
    assert groups == {
        "a": [DeviationGroup(skill_id="a", missing="t4", after="t1", traces=ids("c3", "c6"))]
    }  # one conversation (c5) is not evidence of practice
    assert supported_groups(verdicts, min_traces=2, min_share=0.6) == {}  # 2 of a's 4 traces
    assert "after `t1`, agents used `t4`" in groups["a"][0].describe()
    lone = DeviationGroup(skill_id="a", missing="t4", after=START, traces=ids("c5"))
    assert lone.describe().startswith("at the start")


def _repair(backend: FakeTeacherBackend) -> tuple[Skill, Any]:
    group = DeviationGroup(skill_id="a", missing="t4", after="t1", traces=ids("c3", "c6"))
    by_id = {t.ticket.ticket_id: t for t in TRACES}
    assigned = [by_id[TicketId(i)] for i in ("c1", "c3", "c5", "c6")]
    return repair_skill(
        Teacher(backend),
        A,
        [group],
        by_id,
        assigned,
        catalog=CATALOG,
        policy=POLICY,
        known_skills=frozenset({"a", "b"}),
    )


def test_a_revision_is_kept_only_if_the_check_accepts_it() -> None:
    backend = FakeTeacherBackend([answer("t1", "t4")])
    repaired, outcome = _repair(backend)
    assert outcome.accepted
    assert (outcome.attempts, outcome.gained, outcome.lost) == (1, ("c3", "c6"), ())
    assert outcome.shown == ("c3", "c6")
    assert repaired.version == A.version + 1
    assert set(repaired.provenance.evidence) >= {"c3", "c6"}  # verified routing evidence
    assert reproduced(repaired, TRACES[:1] + TRACES[2:3]) == {"c1", "c3"}
    ((request, _),) = backend.requests
    assert request.task == "trace_repair"
    assert POLICY in request.prompt


def test_a_revision_that_loses_a_path_gets_one_retry() -> None:
    backend = FakeTeacherBackend([answer("t2", "t4"), answer("t1", "t4")])
    _, outcome = _repair(backend)
    assert outcome.accepted
    assert outcome.attempts == 2
    retry = backend.requests[1][0]
    assert retry.task == "trace_repair:retry"
    assert "no longer produces the actions of 1 other conversations" in retry.prompt
    assert "still cannot produce the agents' actions in any of the 2" in retry.prompt


def test_the_old_skill_stays_if_no_revision_passes() -> None:
    backend = FakeTeacherBackend([answer("t2"), answer("t2")])
    kept, outcome = _repair(backend)
    assert kept is A
    assert not outcome.accepted
    assert outcome.lost == ("c1",)
    assert "still cannot produce" in backend.requests[1][0].prompt


def test_deviations_against_the_policy_are_refused_and_recorded() -> None:
    no: list[JsonValue] = [{"deviation": 1, "reason": "the policy requires a check first"}]
    out_of_range: list[JsonValue] = [{"deviation": 3, "reason": "?"}]
    backend = FakeTeacherBackend(
        [answer("t1", refused=out_of_range), answer("t1", refused=no), answer("t1", refused=no)]
    )
    _, outcome = _repair(backend)
    assert not outcome.accepted  # refusing the only deviation gains nothing
    assert outcome.refused == (
        "after `t1`, agents used `t4`, which the skill cannot produce there (2 conversations): "
        "the policy requires a check first",
    )
    assert "refused deviation 3 does not exist" in backend.requests[1][0].prompt


def test_the_unverified_baseline_accepts_any_valid_revision() -> None:
    backend = FakeTeacherBackend([answer("t2")])
    revised, outcome = blind_repair(
        Teacher(backend),
        A,
        [TRACES[1]],
        catalog=CATALOG,
        policy=POLICY,
        known_skills=frozenset({"a", "b"}),
    )
    assert outcome.accepted
    assert outcome.shown == ("c2",)
    assert reproduced(revised, TRACES[:1]) == frozenset()  # it lost c1, and nothing checked
    ((request, _),) = backend.requests
    assert request.task == "blind_repair"
    assert "Recorded conversations" in request.prompt
    assert "Deviation" not in request.prompt


def test_the_repair_prompt_shows_each_deviation_with_its_conversations() -> None:
    long = "x" * (TRANSCRIPT_CHARS + 100)
    prompt = trace_repair_prompt(
        "# skill a",
        [("after `t1`, agents used `t4`", [("message 3", ("t1", "t4"), long[:TRANSCRIPT_CHARS])])],
        CATALOG,
        POLICY,
        ["- fix this"],
    )
    assert "### Deviation 1: after `t1`, agents used `t4`" in prompt
    assert "Agent's actions, in order: t1 -> t4" in prompt
    assert TRACE_POLICY_NOTE in prompt
    assert "## Your previous revision was checked; fix these problems\n- fix this" in prompt
    assert POLICY in prompt
    assert "x" * (TRANSCRIPT_CHARS + 1) not in prompt


@pytest.mark.parametrize("budget", [1, 8])
def test_the_number_of_conversations_shown_is_bounded(budget: int) -> None:
    group = DeviationGroup(skill_id="a", missing="t4", after="t1", traces=ids("c3", "c6"))
    by_id = {t.ticket.ticket_id: t for t in TRACES}
    _, outcome = repair_skill(
        Teacher(FakeTeacherBackend([answer("t1", "t4")])),
        A,
        [group],
        by_id,
        [by_id[TicketId("c1")]],
        catalog=CATALOG,
        policy=None,
        known_skills=frozenset({"a"}),
        max_shown=budget,
    )
    assert len(outcome.shown) == min(budget, 2)


FORCED = skill("f", "t1", "t2")
SHORT = [trace(k, "t1") for k in (11, 12, 13)]  # agents stop after t1; the skill always adds t2
LONG = [trace(14, "t1", "t2")]


def test_forced_extra_steps_are_grouped_by_action_and_position() -> None:
    traces = [*SHORT, *LONG]
    routes = [route(x, "f") for x in traces]
    groups = extra_groups(traces, routes, graphs_of([FORCED]), min_traces=2, min_share=0.5)
    (group,) = groups["f"]
    assert (group.kind, group.missing, group.after, group.traces) == (
        "extra",
        "t2",
        "t1",
        ids("c11", "c12", "c13"),
    )
    assert "the skill always uses `t2`, which agents did not use" in group.describe()
    assert extra_groups(traces, routes, graphs_of([FORCED]), min_traces=4, min_share=0.5) == {}
    assert exactly(FORCED, traces) == {"c14"}


def _repair_extra(backend: FakeTeacherBackend) -> tuple[Skill, Any]:
    traces = [*SHORT, *LONG]
    (group,) = extra_groups(
        traces, [route(x, "f") for x in traces], graphs_of([FORCED]), min_traces=2, min_share=0.5
    )["f"]
    return repair_skill(
        Teacher(backend),
        FORCED,
        [group],
        {x.ticket.ticket_id: x for x in traces},
        traces,
        catalog=CATALOG,
        policy=POLICY,
        known_skills=frozenset({"f"}),
    )


def test_an_extra_step_made_optional_is_accepted() -> None:
    optional: JsonValue = {"skill": optional_last_draft("f", ["t1"], "t2"), "refused": []}
    backend = FakeTeacherBackend([optional])
    repaired, outcome = _repair_extra(backend)
    assert outcome.accepted
    assert outcome.gained == ids("c11", "c12", "c13")
    assert exactly(repaired, [*SHORT, *LONG]) == {"c11", "c12", "c13", "c14"}
    ((request, _),) = backend.requests
    assert request.task == "extra_repair"
    assert "make that action conditional" in request.prompt


def test_dropping_the_step_for_everyone_loses_the_long_path_and_is_rejected() -> None:
    backend = FakeTeacherBackend([answer("t1"), answer("t1")])
    kept, outcome = _repair_extra(backend)
    assert kept is FORCED
    assert not outcome.accepted
    assert outcome.lost == ids("c14")  # c14 needs t2: neither reproduced nor exact any more
    assert "still forces" not in backend.requests[1][0].prompt  # it did gain the short ones


def test_paths_agents_follow_that_no_walk_produces_exactly_are_mined_per_skill() -> None:
    traces = [*SHORT, *LONG]
    routes = [route(x, "f") for x in traces]
    (group,) = path_groups(
        traces, routes, graphs_of([FORCED]), min_traces=2, min_share=0.5, max_paths=8
    )["f"]
    assert (group.kind, group.missing, group.traces) == ("path", "t1", ids("c11", "c12", "c13"))
    assert "agents took the actions `t1`, in this order and no others" in group.describe()
    assert (
        path_groups(traces, routes, graphs_of([FORCED]), min_traces=2, min_share=0.5, max_paths=0)
        == {}
    )
    assert (
        path_groups(traces, routes, graphs_of([FORCED]), min_traces=4, min_share=0.5, max_paths=8)
        == {}
    )


def test_a_mined_path_integrated_as_a_branch_is_accepted() -> None:
    traces = [*SHORT, *LONG]
    (group,) = path_groups(
        traces,
        [route(x, "f") for x in traces],
        graphs_of([FORCED]),
        min_traces=2,
        min_share=0.5,
        max_paths=8,
    )["f"]
    optional: JsonValue = {"skill": optional_last_draft("f", ["t1"], "t2"), "refused": []}
    backend = FakeTeacherBackend([optional])
    repaired, outcome = repair_skill(
        Teacher(backend),
        FORCED,
        [group],
        {x.ticket.ticket_id: x for x in traces},
        traces,
        catalog=CATALOG,
        policy=POLICY,
        known_skills=frozenset({"f"}),
        per_group=1,
    )
    assert outcome.accepted
    assert outcome.gained == ids("c11", "c12", "c13")
    assert exactly(repaired, traces) == {"c11", "c12", "c13", "c14"}
    ((request, _),) = backend.requests
    assert request.task == "path_repair"
    assert "integrate these paths into the skill" in request.prompt


def _guarded(*tools: str, needs: str = "") -> Skill:
    """A chain over ``tools`` whose last tool needs confirmation, optionally guarded by an
    invariant on ``needs``."""
    base = skill("refund_order", *tools)
    effect = SideEffect.model_validate(
        {
            "tool": tools[-1],
            "irreversible": False,
            "description": "x",
            "requires_confirmation": True,
        }
    )
    invariants = (
        (
            Invariant.model_validate(
                {
                    "rule_id": "checked",
                    "description": "checked first",
                    "must_hold": parse_condition(f"exists(${needs})"),
                    "guards": [tools[-1]],
                    "queue": "supervisor",
                }
            ),
        )
        if needs
        else ()
    )
    policy = base.policy.model_copy(update={"side_effects": (effect,), "invariants": invariants})
    return base.model_copy(update={"policy": policy})


def test_the_guard_flags_a_revision_that_skips_a_check_before_a_consequential_tool() -> None:
    old = _guarded("lookup_check", "lookup_refund")
    assert opened_skips(old, _guarded("lookup_refund")) == ("lookup_refund without lookup_check",)
    assert opened_skips(old, old) == ()
    # an invariant on the tool that needs the skipped check's output still enforces it
    assert opened_skips(old, _guarded("lookup_refund", needs="record_0")) == ()
