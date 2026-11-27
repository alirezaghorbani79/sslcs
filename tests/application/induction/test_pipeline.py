from collections.abc import Sequence

from pydantic import JsonValue

from sslcs.application.induction.pipeline import (
    InductionConfig,
    InductionPipeline,
    InductionResult,
)
from sslcs.application.induction.steps import DIALOGUE
from sslcs.application.teacher import Teacher
from sslcs.domain.ids import SkillId
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from tests.application.induction.world import VOCABULARY, WorldTeacher, ticket
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

SAMPLE = [
    ticket(1, "please cancel my order"),
    ticket(2, "where is my refund"),
    ticket(3, "cancel purchase now"),
    ticket(4, "hello?"),
]
POOL = [
    ticket(10, "cancel my order please"),  # routed to cancel_order: not sent to the teacher
    ticket(11, "forgot my password"),  # gap: no password skill yet
    ticket(12, "password reset needed"),
    ticket(13, "cancel this refund thing"),  # ambiguous: unrouted, then enriches cancel_order
    ticket(14, "good morning"),  # off-topic
]
CONFIG = InductionConfig(route_threshold=0.8, merge_threshold=0.99, gap_rounds=1, workers=2)


def _run(
    world: WorldTeacher | None = None,
    config: InductionConfig = CONFIG,
    sample: Sequence[Ticket] = SAMPLE,
    pool: Sequence[Ticket] = POOL,
) -> tuple[InductionResult, FunctionTeacherBackend, list[str]]:
    backend = FunctionTeacherBackend(world or WorldTeacher())
    messages: list[str] = []
    pipeline = InductionPipeline(
        Teacher(backend), KeywordEmbedder(VOCABULARY), config, progress=messages.append
    )
    return pipeline.run(sample, pool), backend, messages


def test_initial_round_and_gap_fill() -> None:
    backend = FunctionTeacherBackend(WorldTeacher())
    messages: list[str] = []
    pipeline = InductionPipeline(
        Teacher(backend), KeywordEmbedder(VOCABULARY), CONFIG, progress=messages.append
    )
    result = pipeline.run(SAMPLE, POOL)

    initial, gap = result.rounds
    assert (initial.kind, initial.tickets, initial.groups) == ("initial", 4, 2)
    assert initial.created == ("cancel_order", "track_refund")
    assert initial.unassigned == 1
    assert initial.new_tools == ("lookup_cancel_order", "lookup_track_refund")
    assert (gap.kind, gap.tickets) == ("gap_fill", 4)  # everything except the routed ticket 10
    assert gap.created == ("reset_password",)
    assert gap.enriched == ("cancel_order",)
    assert gap.new_tools == ("lookup_reset_password",)
    assert gap.unassigned == 1

    library = result.library
    assert [s.skill_id for s in library.skills] == [
        "cancel_order",
        "track_refund",
        "reset_password",
    ]
    assert library.issues() == []
    cancel = library.get(SkillId("cancel_order"))
    assert cancel is not None
    assert cancel.provenance.evidence == ("w001", "w003", "w013")
    assert "cancel this refund thing" in cancel.scheduling.intent_examples
    assert result.catalog.names() == {
        "lookup_cancel_order",
        "lookup_track_refund",
        "lookup_reset_password",
    }
    assert "w010" not in result.used_tickets
    assert len(result.used_tickets) == 8
    assert backend.tasks().count("inventory") == 2
    assert backend.tasks().count("write_skill") == 3
    assert result.teacher_usage["write_skill"].calls == 3
    assert any("gap search: 4/5 pool tickets unrouted" in m for m in messages)


def test_gap_round_sends_least_similar_tickets_first() -> None:
    config = CONFIG.model_copy(update={"gap_sample_size": 2})
    _, backend, _ = _run(config=config)
    gap_inventory = [r for r in backend.requests if r.task == "inventory"][1]
    tickets_section = gap_inventory.prompt.split("## Tickets (2)\n", 1)[1]
    # the two password tickets and "good morning" share only the bias dimension (lowest score);
    # the first two of them in pool order are sent
    assert tickets_section.startswith("1. forgot my password\n2. password reset needed")


def test_stops_when_everything_is_routed() -> None:
    result, backend, messages = _run(pool=[ticket(10, "cancel my order please")])
    assert len(result.rounds) == 1
    assert "round 1: no unrouted pool tickets left; stopping" in messages
    assert backend.tasks().count("inventory") == 1


def test_no_gap_rounds() -> None:
    config = CONFIG.model_copy(update={"gap_rounds": 0})
    result, _, _ = _run(config=config)
    assert len(result.rounds) == 1


def test_empty_initial_library_sends_pool_directly() -> None:
    world = WorldTeacher()
    world.no_groups = True
    result, backend, _ = _run(world)
    assert [r.groups for r in result.rounds] == [0, 0]
    assert "tool_catalog" not in backend.tasks()
    gap_prompt = [r for r in backend.requests if r.task == "inventory"][1].prompt
    assert "## Tickets (5)" in gap_prompt


def test_failed_skill_is_reported_and_dropped_from_prerequisites() -> None:
    world = WorldTeacher()
    world.always_invalid.add("track_refund")
    world.prerequisites["cancel_order"] = ["track_refund"]
    config = CONFIG.model_copy(update={"gap_rounds": 0, "max_repairs": 1})
    result, _, messages = _run(world, config)
    (round_0,) = result.rounds
    assert round_0.created == ("cancel_order",)
    (failure,) = round_0.failed
    assert failure.skill_id == "track_refund"
    assert failure.tickets == 1
    assert any("unknown tool 'no_such_tool'" in p for p in failure.problems)
    cancel = result.library.get(SkillId("cancel_order"))
    assert cancel is not None
    assert cancel.scheduling.prerequisites == ()
    assert "  x track_refund: still invalid after repairs" in messages


def test_repaired_skill_is_created() -> None:
    world = WorldTeacher()
    world.invalid_first_draft.add("cancel_order")
    result, backend, _ = _run(world, CONFIG.model_copy(update={"gap_rounds": 0}))
    assert result.rounds[0].created == ("cancel_order", "track_refund")
    assert backend.tasks().count("write_skill:repair") == 1


def test_merge_of_overlapping_skills() -> None:
    world = WorldTeacher()
    world.merge_pairs.add(frozenset({"cancel_order", "track_refund"}))
    config = CONFIG.model_copy(update={"gap_rounds": 0, "merge_threshold": -1.0})
    result, backend, _ = _run(world, config)
    (round_0,) = result.rounds
    (merge,) = round_0.merges
    assert (merge.first, merge.second, merge.merged) == ("cancel_order", "track_refund", True)
    library = result.library
    assert [s.skill_id for s in library.skills] == ["cancel_order"]
    merged = library.skills[0]
    assert set(merged.provenance.evidence) == {"w001", "w003", "w002"}
    assert merged.provenance.note == "merged track_refund"
    assert backend.tasks().count("write_skill") == 3  # two skills + the merged rewrite


def test_merge_declined_keeps_both() -> None:
    config = CONFIG.model_copy(update={"gap_rounds": 0, "merge_threshold": -1.0})
    result, backend, _ = _run(config=config)
    (merge,) = result.rounds[0].merges
    assert not merge.merged
    assert merge.reason == "scripted"
    assert len(result.library.skills) == 2
    assert backend.tasks().count("merge_decision") == 1


class _BrokenMergeWorld(WorldTeacher):
    """Merging is approved, but the merged rewrite is always invalid."""

    def draft(self, prompt: str, repair: bool) -> JsonValue:
        answer = super().draft(prompt, repair)
        if "Also covers" in prompt and isinstance(answer, dict):
            structure = answer["structure"]
            assert isinstance(structure, dict)
            structure["entry_scene"] = "S_NOPE"
        return answer


def test_failed_merge_keeps_both() -> None:
    world = _BrokenMergeWorld()
    world.merge_pairs.add(frozenset({"cancel_order", "track_refund"}))
    config = CONFIG.model_copy(update={"gap_rounds": 0, "merge_threshold": -1.0, "max_repairs": 0})
    result, _, _ = _run(world, config)
    (merge,) = result.rounds[0].merges
    assert not merge.merged
    assert "merged skill stayed invalid" in merge.reason
    assert len(result.library.skills) == 2


def test_parallel_and_sequential_runs_agree() -> None:
    sequential, _, _ = _run(config=CONFIG.model_copy(update={"workers": 1}))
    parallel, _, _ = _run(config=CONFIG.model_copy(update={"workers": 4}))
    assert sequential == parallel


def test_pipeline_is_reusable() -> None:
    backend = FunctionTeacherBackend(WorldTeacher())
    pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), CONFIG)
    first = pipeline.run(SAMPLE, POOL)
    second = pipeline.run(SAMPLE, POOL)
    assert first.library == second.library


def test_empty_gap_pool_stops() -> None:
    result, _, messages = _run(pool=[])
    assert len(result.rounds) == 1
    assert "round 1: no unrouted pool tickets left; stopping" in messages


def test_merge_skips_pairs_with_an_absorbed_skill() -> None:
    world = WorldTeacher()
    world.merge_pairs.add(frozenset({"cancel_order", "track_refund"}))
    sample = [*SAMPLE, ticket(5, "reset my password")]
    config = CONFIG.model_copy(update={"gap_rounds": 0, "merge_threshold": -1.0})
    result, backend, _ = _run(world, config, sample=sample)
    records = [(m.first, m.second, m.merged) for m in result.rounds[0].merges]
    assert ("cancel_order", "track_refund", True) in records
    assert all(
        "track_refund" not in (first, second) for first, second, merged in records if not merged
    )
    assert [s.skill_id for s in result.library.skills] == ["cancel_order", "reset_password"]
    # three candidate pairs, but the pair involving the absorbed skill is never asked about
    assert backend.tasks().count("merge_decision") == 2


def test_merge_does_not_recheck_pairs_of_old_skills() -> None:
    config = CONFIG.model_copy(update={"merge_threshold": -1.0})
    result, backend, _ = _run(config=config)
    initial, gap = result.rounds
    assert [(m.first, m.second) for m in initial.merges] == [("cancel_order", "track_refund")]
    assert {frozenset((m.first, m.second)) for m in gap.merges} == {
        frozenset({"cancel_order", "reset_password"}),
        frozenset({"track_refund", "reset_password"}),
    }
    assert backend.tasks().count("merge_decision") == 3


DISCOVERY = CONFIG.model_copy(
    update={"gap_rounds": 0, "audit_groups": True, "place_leftovers": True}
)
PLAIN = CONFIG.model_copy(update={"gap_rounds": 0})


def _tasks(backend: FunctionTeacherBackend) -> list[str]:
    return [r.task for r in backend.requests]


def _evidence(result: InductionResult, skill_id: str) -> set[str]:
    skill = next(s for s in result.library.skills if s.skill_id == skill_id)
    return set(skill.provenance.evidence)


def test_without_discovery_an_absorbed_request_has_no_skill() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    result, backend, _ = _run(world, PLAIN)
    assert [s.skill_id for s in result.library.skills] == ["cancel_order"]
    assert "w002" in _evidence(result, "cancel_order")  # the refund ticket, absorbed
    assert "audit_group" not in _tasks(backend)
    assert "place_leftovers" not in _tasks(backend)
    (report,) = result.rounds
    assert (report.audited_out, report.leftovers, report.leftover_groups) == (0, 0, ())


def test_audit_takes_out_a_misfit_and_placement_gives_it_a_skill() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    result, backend, messages = _run(world, DISCOVERY)
    assert sorted(s.skill_id for s in result.library.skills) == ["cancel_order", "track_refund"]
    assert _evidence(result, "track_refund") == {"w002"}  # founded by a single ticket
    assert _evidence(result, "cancel_order") == {"w001", "w003"}
    (report,) = result.rounds
    assert report.audited_out == 1
    assert report.leftovers == 2  # the misfit and the vague "hello?"
    assert report.leftover_groups == ("track_refund",)
    assert report.unassigned == 1  # "hello?" stays unassigned
    assert report.groups == 2
    assert _tasks(backend).count("audit_group") == 1  # only the multi-ticket group
    assert "  audit cancel_order: 1 misfit(s)" in messages
    assert "  + new group from left-overs: track_refund" in messages


def test_unassigned_tickets_are_placed_without_an_audit_finding() -> None:
    world = WorldTeacher()
    world.drop = {"track_refund"}
    result, _, _ = _run(world, DISCOVERY)
    assert "track_refund" in {s.skill_id for s in result.library.skills}
    (report,) = result.rounds
    assert (report.audited_out, report.leftovers, report.leftover_groups) == (
        0,
        2,
        ("track_refund",),
    )


def test_a_left_over_ticket_joins_its_group() -> None:
    world = WorldTeacher()
    world.drop_texts = {"cancel purchase now"}
    result, _, _ = _run(world, DISCOVERY)
    assert _evidence(result, "cancel_order") == {"w001", "w003"}
    (report,) = result.rounds
    assert report.leftover_groups == ()
    assert report.unassigned == 1


def test_an_audit_that_finds_nothing_changes_nothing() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    world.audit_keeps_all = True
    result, _, _ = _run(world, DISCOVERY)
    assert [s.skill_id for s in result.library.skills] == ["cancel_order"]
    assert result.rounds[0].audited_out == 0


def test_only_placement_enabled() -> None:
    world = WorldTeacher()
    world.drop = {"track_refund"}
    config = DISCOVERY.model_copy(update={"audit_groups": False})
    result, backend, _ = _run(world, config)
    assert "track_refund" in {s.skill_id for s in result.library.skills}
    assert "audit_group" not in _tasks(backend)


def test_only_audit_enabled_leaves_misfits_unassigned() -> None:
    world = WorldTeacher()
    world.absorb = {"track_refund": "cancel_order"}
    config = DISCOVERY.model_copy(update={"place_leftovers": False})
    result, backend, _ = _run(world, config)
    assert [s.skill_id for s in result.library.skills] == ["cancel_order"]
    assert "w002" not in _evidence(result, "cancel_order")  # taken out, not placed again
    (report,) = result.rounds
    assert (report.audited_out, report.leftovers, report.unassigned) == (1, 0, 2)
    assert "place_leftovers" not in _tasks(backend)


def test_placement_in_a_gap_round_can_enrich_an_existing_skill() -> None:
    world = WorldTeacher()
    world.drop_texts = {"cancel this refund thing"}  # gap-round inventory leaves it out
    config = CONFIG.model_copy(update={"audit_groups": True, "place_leftovers": True})
    result, _, _ = _run(world, config)
    gap = result.rounds[1]
    assert "cancel_order" in gap.enriched
    assert gap.enriched.count("cancel_order") == 1
    assert "w013" in _evidence(result, "cancel_order")


FIXED = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": f"lookup_{s}", "description": "look up", "kind": "read"}
            for s in ("cancel_order", "track_refund", "reset_password")
        ]
    }
)


def test_a_fixed_catalog_replaces_the_teachers_proposal() -> None:
    backend = FunctionTeacherBackend(WorldTeacher())
    pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), CONFIG)
    result = pipeline.run(SAMPLE, POOL, catalog=FIXED)
    assert not any(r.task.startswith("tool_catalog") for r in backend.requests)
    assert result.catalog == FIXED
    assert all(r.new_tools == () for r in result.rounds)
    assert sorted(s.skill_id for s in result.library.skills) == [
        "cancel_order",
        "reset_password",
        "track_refund",
    ]


def test_a_skill_needing_a_tool_outside_the_fixed_catalog_fails() -> None:
    partial = ToolCatalog(tools=tuple(t for t in FIXED.tools if t.name != "lookup_track_refund"))
    backend = FunctionTeacherBackend(WorldTeacher())
    pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), PLAIN)
    result = pipeline.run(SAMPLE, catalog=partial)
    assert [s.skill_id for s in result.library.skills] == ["cancel_order"]
    (failed,) = result.rounds[0].failed
    assert failed.skill_id == "track_refund"
    assert any("lookup_track_refund" in problem for problem in failed.problems)


def test_the_policy_reaches_every_skill_prompt() -> None:
    backend = FunctionTeacherBackend(WorldTeacher())
    pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), PLAIN)
    pipeline.run(SAMPLE, catalog=FIXED, policy="Always authenticate the customer first.")
    writes = [r for r in backend.requests if r.task == "write_skill"]
    assert writes
    assert all("Always authenticate the customer first." in r.prompt for r in writes)
    assert all("## Working with the backend" in r.prompt for r in writes)  # fixed catalog
    assert all("## Company policy" not in r.prompt for r in backend.requests if r not in writes)
    plain = FunctionTeacherBackend(WorldTeacher())
    InductionPipeline(Teacher(plain), KeywordEmbedder(VOCABULARY), PLAIN).run(SAMPLE)
    assert all("## Company policy" not in r.prompt for r in plain.requests)
    assert all("## Working with the backend" not in r.prompt for r in plain.requests)


COMPOUND = [
    ticket(1, "please cancel my order ; where is my refund"),
    ticket(2, "cancel purchase now"),
    ticket(3, "where is my refund"),
]


def test_without_splitting_a_compound_ticket_loses_its_second_request() -> None:
    result, _, _ = _run(config=PLAIN, sample=COMPOUND)
    assert "w001" in _evidence(result, "cancel_order")  # grouped by its first request only
    assert "w001" not in _evidence(result, "track_refund")
    assert result.requests == ()
    assert result.rounds[0].requests == 0


def test_splitting_gives_each_request_to_its_skill() -> None:
    config = PLAIN.model_copy(update={"split_requests": True})
    result, backend, messages = _run(config=config, sample=COMPOUND)
    assert _evidence(result, "cancel_order") == {"w001#r1", "w002"}
    assert _evidence(result, "track_refund") == {"w001#r2", "w003"}
    assert [(r.ticket_id, r.text) for r in result.requests] == [
        ("w001#r1", "please cancel my order"),
        ("w001#r2", "where is my refund"),
    ]
    (report,) = result.rounds
    assert (report.tickets, report.requests) == (3, 4)
    assert result.used_tickets == ("w001", "w002", "w003")  # what was read: original tickets
    assert backend.requests[0].task == "split_requests"
    assert "round 0: 3 tickets hold 4 requests" in messages


LOOKUPS = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": f"lookup_{s}", "description": "look up", "kind": "read"}
            for s in ("cancel_order", "track_refund", "reset_password")
        ]
    }
)


def _prompts(backend: FunctionTeacherBackend, task: str) -> list[str]:
    return [r.prompt for r in backend.requests if r.task == task]


def test_merged_skills_are_written_with_the_policy_too() -> None:
    world = WorldTeacher()
    world.merge_pairs.add(frozenset({"cancel_order", "track_refund"}))
    config = CONFIG.model_copy(update={"gap_rounds": 0, "merge_threshold": -1.0})
    backend = FunctionTeacherBackend(world)
    pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), config)
    result = pipeline.run(SAMPLE, policy="Always confirm before cancelling.")
    assert result.rounds[0].merges[0].merged
    writes = _prompts(backend, "write_skill")
    assert len(writes) == 3  # two skills and the merged rewrite
    assert all("Always confirm before cancelling." in prompt for prompt in writes)


def test_skills_can_be_written_from_whole_conversations() -> None:
    conversations = [
        t.model_copy(update={"metadata": {DIALOGUE: f"Customer: {t.text}\nAgent: done #{n}"}})
        for n, t in enumerate(SAMPLE[:3])
    ]
    config = CONFIG.model_copy(update={"gap_rounds": 0, "skill_input": "dialogues"})
    backend = FunctionTeacherBackend(WorldTeacher())
    pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), config)
    pipeline.run([*conversations, SAMPLE[3]])
    (inventory,) = _prompts(backend, "inventory")
    assert "Agent: done" not in inventory  # grouping reads the tickets only
    writes = _prompts(backend, "write_skill")
    cancel = next(p for p in writes if "'cancel_order'" in p)
    assert "## Past conversations in which agents resolved such requests (2)" in cancel
    assert "### Conversation 1\nCustomer: please cancel my order\nAgent: done #0" in cancel
    assert "the customers' requests in these conversations" in cancel


def test_backend_guidance_can_be_switched_off_for_a_fixed_catalog() -> None:
    for guidance in (True, False):
        config = CONFIG.model_copy(update={"gap_rounds": 0, "backend_guidance": guidance})
        backend = FunctionTeacherBackend(WorldTeacher())
        pipeline = InductionPipeline(Teacher(backend), KeywordEmbedder(VOCABULARY), config)
        pipeline.run(SAMPLE, catalog=LOOKUPS)
        writes = _prompts(backend, "write_skill")
        assert writes
        assert all(("## Working with the backend" in p) is guidance for p in writes)
