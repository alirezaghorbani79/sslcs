"""Group refinement: splitting groups whose tickets need different resolutions."""

from collections.abc import Sequence

from sslcs.application.induction.models import GroupRefinement, TicketGroup
from sslcs.application.induction.pipeline import InductionConfig, InductionPipeline, InductionResult
from sslcs.application.induction.steps import Group, check_refinement, refine_group
from sslcs.application.teacher import Teacher
from sslcs.domain.ticket import Ticket
from tests.application.induction.world import VOCABULARY, WorldTeacher, ticket
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

# two cancel tickets, two refund tickets: enough for a merged group to reach the minimum size
SAMPLE = [
    ticket(1, "please cancel my order"),
    ticket(2, "where is my refund"),
    ticket(3, "cancel purchase now"),
    ticket(4, "my refund has not arrived"),
]
BASE = InductionConfig(
    route_threshold=0.8, merge_threshold=0.99, gap_rounds=0, workers=2, refine_min_tickets=3
)
REFINE = BASE.model_copy(update={"refine_groups": True})


def _run(
    world: WorldTeacher, config: InductionConfig, sample: Sequence[Ticket] = SAMPLE
) -> tuple[InductionResult, FunctionTeacherBackend, list[str]]:
    backend = FunctionTeacherBackend(world)
    messages: list[str] = []
    pipeline = InductionPipeline(
        Teacher(backend), KeywordEmbedder(VOCABULARY), config, progress=messages.append
    )
    return pipeline.run(sample, []), backend, messages


def _evidence(result: InductionResult, skill_id: str) -> set[str]:
    skill = next(s for s in result.library.skills if s.skill_id == skill_id)
    return set(skill.provenance.evidence)


def _sub(skill_id: str, tickets: tuple[int, ...]) -> TicketGroup:
    return TicketGroup(skill_id=skill_id, name=skill_id, description="d", tickets=tickets)


def test_check_refinement_requires_a_partition_with_free_ids() -> None:
    taken = frozenset({"own", "other"})
    good = GroupRefinement(subgroups=(_sub("own", (1, 2)), _sub("fresh", (3,))))
    assert check_refinement(good, 3, "own", taken) == []
    bad = GroupRefinement(subgroups=(_sub("other", (1, 4)), _sub("x", (1,)), _sub("x", (2,))))
    problems = check_refinement(bad, 3, "own", taken)
    assert "ticket number 4 does not exist (the group has 3 tickets)" in problems
    assert "ticket 1 appears 2 times; each ticket must be in exactly one subgroup" in problems
    assert "tickets [3] are in no subgroup; every ticket must be placed" in problems
    assert "skill_id 'x' is used by 2 subgroups" in problems
    assert "skill_id 'other' is already taken; choose another" in problems


def test_refine_group_keeps_a_coherent_group_and_splits_a_mixed_one() -> None:
    world = WorldTeacher()
    teacher = Teacher(FunctionTeacherBackend(world))
    coherent = Group(spec=_sub("cancel_order", (1, 2)), tickets=(SAMPLE[0], SAMPLE[2]))
    assert refine_group(teacher, coherent, frozenset({"cancel_order"})) == (coherent,)
    mixed = Group(spec=_sub("cancel_order", (1, 2, 3, 4)), tickets=tuple(SAMPLE))
    parts = refine_group(teacher, mixed, frozenset({"cancel_order"}))
    assert [(g.spec.skill_id, [t.ticket_id for t in g.tickets]) for g in parts] == [
        ("cancel_order", ["w001", "w003"]),
        ("track_refund", ["w002", "w004"]),
    ]


def test_an_invalid_refinement_is_repaired() -> None:
    world = WorldTeacher()
    world.refine_first_drops = True
    backend = FunctionTeacherBackend(world)
    mixed = Group(spec=_sub("cancel_order", (1, 2, 3, 4)), tickets=tuple(SAMPLE))
    parts = refine_group(Teacher(backend), mixed, frozenset({"cancel_order"}))
    assert sum(len(g.tickets) for g in parts) == 4
    assert backend.tasks() == ["refine_group", "refine_group:repair"]


def test_without_refinement_a_merged_group_stays_one_skill() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    result, backend, _ = _run(world, BASE)
    assert [s.skill_id for s in result.library.skills] == ["cancel_order"]
    assert "refine_group" not in backend.tasks()
    (report,) = result.rounds
    assert (report.refined, report.refined_into) == ((), 0)


def test_refinement_splits_a_merged_group_into_two_skills() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    result, backend, messages = _run(world, REFINE)
    assert sorted(s.skill_id for s in result.library.skills) == ["cancel_order", "track_refund"]
    assert _evidence(result, "cancel_order") == {"w001", "w003"}
    assert _evidence(result, "track_refund") == {"w002", "w004"}
    (report,) = result.rounds
    assert report.refined == ("cancel_order",)
    assert report.refined_into == 2
    assert report.groups == 2
    assert backend.tasks().count("refine_group") == 1
    assert "  refine cancel_order: split into cancel_order, track_refund" in messages


def test_small_and_coherent_groups_are_left_alone() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    small = REFINE.model_copy(update={"refine_min_tickets": 5})
    result, backend, _ = _run(world, small)
    assert [s.skill_id for s in result.library.skills] == ["cancel_order"]
    assert "refine_group" not in backend.tasks()  # the 4-ticket group is below the minimum
    keeps = WorldTeacher()
    keeps.absorb = {"track_refund": "cancel_order"}
    keeps.refine_keeps_all = True
    kept, kept_backend, _ = _run(keeps, REFINE)
    assert [s.skill_id for s in kept.library.skills] == ["cancel_order"]
    assert kept_backend.tasks().count("refine_group") == 1
    assert kept.rounds[0].refined == ()


def test_subgroup_ids_from_different_groups_never_collide() -> None:
    """Both groups are refined independently and both name their new subgroup 'extra'."""
    world = WorldTeacher()
    world.refine_split_last = "extra"
    result, _, messages = _run(world, REFINE.model_copy(update={"refine_min_tickets": 2}))
    ids = sorted(s.skill_id for s in result.library.skills)
    assert ids == ["cancel_order", "extra", "extra_2", "track_refund"]
    assert _evidence(result, "extra") == {"w003"}  # last cancel ticket keeps the name
    assert _evidence(result, "extra_2") == {"w004"}  # last refund ticket, renamed
    assert result.rounds[0].refined == ("cancel_order", "track_refund")
    assert result.rounds[0].refined_into == 4
    assert "  refine cancel_order: split into cancel_order, extra" in messages
