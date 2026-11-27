from typing import Any

import pytest
from pydantic import JsonValue, ValidationError

from sslcs.application.induction.models import (
    GroupAudit,
    RequestSplit,
    SkillDraft,
    SkillInventory,
    TicketGroup,
    TicketRequest,
)
from sslcs.application.induction.steps import (
    PARENT,
    Group,
    add_examples,
    audit_group,
    check_audit,
    check_catalog_additions,
    check_inventory,
    check_split,
    decide_merge,
    draft_check,
    draft_to_skill,
    find_overlaps,
    imagine_requests,
    place_leftovers,
    propose_catalog,
    propose_inventory,
    skill_problems,
    split_requests,
    write_skill,
)
from sslcs.application.repair import RepairFailedError
from sslcs.application.teacher import Teacher
from sslcs.domain.ids import TicketId
from sslcs.domain.layers import RuleSource
from sslcs.domain.skill import Origin, Skill
from sslcs.domain.tools import ToolCatalog
from tests.application.induction.world import VOCABULARY, WorldTeacher, simple_draft, ticket
from tests.fakes import FakeTeacherBackend, FunctionTeacherBackend, KeywordEmbedder
from tests.helpers import example_skill

TICKETS = [
    ticket(1, "please cancel my order"),
    ticket(2, "where is my refund"),
    ticket(3, "cancel purchase now"),
    ticket(4, "hello?"),
]
CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": f"lookup_{s}", "description": "look up", "kind": "read"}
            for s in ("cancel_order", "track_refund")
        ]
    }
)


def _inventory(**fields: Any) -> SkillInventory:
    base: dict[str, Any] = {"groups": [], "existing": [], "unassigned": []}
    return SkillInventory.model_validate({**base, **fields})


def _group(skill_id: str, tickets: list[int]) -> dict[str, Any]:
    return {"skill_id": skill_id, "name": skill_id, "description": "d", "tickets": tickets}


def _teacher(world: WorldTeacher | None = None) -> tuple[Teacher, FunctionTeacherBackend]:
    backend = FunctionTeacherBackend(world or WorldTeacher())
    return Teacher(backend), backend


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"groups": [_group("a", [1, 9])]}, "ticket number 9 does not exist"),
        ({"groups": [_group("a", [1])], "unassigned": [1]}, "ticket 1 appears 2 times"),
        ({"groups": [_group("a", [1]), _group("a", [2])]}, "skill_id 'a' is used by 2 groups"),
        ({"groups": [_group("old", [1])]}, "skill_id 'old' already exists"),
        ({"existing": [{"skill_id": "ghost", "tickets": [1]}]}, "unknown skill 'ghost'"),
    ],
)
def test_check_inventory(fields: dict[str, Any], expected: str) -> None:
    problems = check_inventory(_inventory(**fields), 4, frozenset({"old"}))
    assert any(expected in p for p in problems), problems


def test_check_inventory_accepts_valid_answer() -> None:
    inventory = _inventory(
        groups=[_group("a", [1, 3])], existing=[{"skill_id": "old", "tickets": [2]}], unassigned=[4]
    )
    assert check_inventory(inventory, 4, frozenset({"old"})) == []


def test_inventory_model_rejects_empty_groups() -> None:
    with pytest.raises(ValidationError):
        _inventory(groups=[_group("a", [])])


def test_propose_inventory_maps_numbers_to_tickets() -> None:
    teacher, backend = _teacher()
    inventory = propose_inventory(teacher, TICKETS)
    assert [(g.spec.skill_id, [t.ticket_id for t in g.tickets]) for g in inventory.groups] == [
        ("cancel_order", ["w001", "w003"]),
        ("track_refund", ["w002"]),
    ]
    assert inventory.existing == ()
    assert [t.ticket_id for t in inventory.unassigned] == ["w004"]
    assert backend.tasks() == ["inventory"]


def test_unmentioned_tickets_count_as_unassigned() -> None:
    answer: JsonValue = {"groups": [_group("cancel_order", [1])]}
    teacher = Teacher(FakeTeacherBackend([answer]))
    inventory = propose_inventory(teacher, TICKETS)
    assert [t.ticket_id for t in inventory.unassigned] == ["w002", "w003", "w004"]


def test_propose_inventory_with_existing_skills_repairs_bad_answers() -> None:
    bad: JsonValue = {"groups": [_group("request_refund", [2])]}
    good: JsonValue = {"groups": [], "existing": [{"skill_id": "request_refund", "tickets": [2]}]}
    backend = FakeTeacherBackend([bad, good])
    inventory = propose_inventory(Teacher(backend), TICKETS, [example_skill("request_refund")])
    assert inventory.existing == ((TicketId("request_refund"), (TICKETS[1],)),)
    assert "- request_refund: Request refund." in backend.requests[0][0].prompt
    assert backend.requests[1][0].task == "inventory:repair"


def test_propose_catalog_initial_and_extension() -> None:
    teacher, backend = _teacher()
    groups = [
        Group(spec=TicketGroup.model_validate(_group("cancel_order", [1])), tickets=(TICKETS[0],))
    ]
    catalog = propose_catalog(teacher, groups)
    assert catalog.names() == {"lookup_cancel_order"}
    more = [
        *groups,
        Group(spec=TicketGroup.model_validate(_group("track_refund", [2])), tickets=(TICKETS[1],)),
    ]
    extended = propose_catalog(teacher, more, catalog)
    assert extended.names() == {"lookup_cancel_order", "lookup_track_refund"}
    assert backend.tasks() == ["tool_catalog", "tool_catalog_extension"]
    assert "e.g. please cancel my order" in backend.requests[0].prompt


def test_catalog_extension_may_not_redefine_tools() -> None:
    assert check_catalog_additions(CATALOG, CATALOG) == [
        "tool 'lookup_cancel_order' already exists; do not redefine it",
        "tool 'lookup_track_refund' already exists; do not redefine it",
    ]
    redefined: JsonValue = {
        "tools": [{"name": "lookup_cancel_order", "description": "x", "kind": "read"}]
    }
    fixed: JsonValue = {"tools": []}
    backend = FakeTeacherBackend([redefined, fixed])
    group = Group(spec=TicketGroup.model_validate(_group("x", [1])), tickets=(TICKETS[0],))
    assert propose_catalog(Teacher(backend), [group], CATALOG) == CATALOG


def _draft(skill_id: str = "cancel_order") -> SkillDraft:
    return SkillDraft.model_validate(simple_draft(skill_id, ["cancel it"]))


def test_draft_to_skill_sets_identity() -> None:
    skill = draft_to_skill(_draft(), "cancel_order", [TicketId("w001")])
    assert skill.skill_id == "cancel_order"
    assert skill.scheduling.intent == "cancel_order"  # overwritten
    assert skill.version == 1
    assert skill.provenance.origin is Origin.INDUCED
    assert skill.provenance.evidence == ("w001",)


def test_draft_rules_are_attributed_to_the_teacher() -> None:
    data = simple_draft("cancel_order", ["x"])
    rule = {
        "rule_id": "r",
        "description": "d",
        "when": 'nl("angry")',
        "queue": "q",
        "source": "policy_doc",
    }
    data["policy"]["escalation_rules"] = [rule]
    data["policy"]["invariants"] = [
        {
            **rule,
            "rule_id": "inv",
            "must_hold": "exists($record)",
            "guards": ["lookup_cancel_order"],
        }
    ]
    del data["policy"]["invariants"][0]["when"]
    skill = draft_to_skill(SkillDraft.model_validate(data), "cancel_order", [])
    assert skill.policy.escalation_rules[0].source is RuleSource.TEACHER
    assert skill.policy.invariants[0].source is RuleSource.TEACHER
    documented = draft_to_skill(
        SkillDraft.model_validate(data), "cancel_order", [], rule_source=RuleSource.POLICY_DOC
    )
    assert documented.policy.escalation_rules[0].source is RuleSource.POLICY_DOC


def test_skill_problems_lists_graph_issues() -> None:
    data = simple_draft("cancel_order", ["x"])
    data["structure"]["entry_scene"] = "S_NOPE"
    with pytest.raises(ValidationError) as info:
        draft_to_skill(SkillDraft.model_validate(data), "cancel_order", [])
    assert skill_problems(info.value) == [
        "[error] unknown_entry_scene at structure: unknown 'S_NOPE'"
    ]


def test_skill_problems_falls_back_to_field_errors() -> None:
    with pytest.raises(ValidationError) as info:
        Skill.model_validate({"skill_id": "x"})
    assert any("Field required" in p for p in skill_problems(info.value))


def test_draft_check() -> None:
    check = draft_check("cancel_order", [], CATALOG, frozenset({"auth"}))
    assert check(_draft()) == []
    assert any("unknown tool 'lookup_other'" in p for p in check(_draft("other")))
    data = simple_draft("cancel_order", ["x"])
    data["scheduling"]["prerequisites"] = ["ghost"]
    assert check(SkillDraft.model_validate(data)) == [
        "prerequisite 'ghost' is not an existing skill; known: ['auth']"
    ]
    data["structure"]["entry_scene"] = "S_NOPE"
    assert any("unknown_entry_scene" in p for p in check(SkillDraft.model_validate(data)))


def test_write_skill_with_repair() -> None:
    world = WorldTeacher()
    world.invalid_first_draft.add("cancel_order")
    teacher, backend = _teacher(world)
    group = Group(
        spec=TicketGroup.model_validate(_group("cancel_order", [1, 3])),
        tickets=(TICKETS[0], TICKETS[2]),
    )
    skill = write_skill(teacher, group, CATALOG, [("cancel_order", "self"), ("auth", "Auth.")])
    assert skill.skill_id == "cancel_order"
    assert skill.provenance.evidence == ("w001", "w003")
    assert backend.tasks() == ["write_skill", "write_skill:repair"]
    prompt = backend.requests[0].prompt
    assert "- auth: Auth." in prompt
    assert "- cancel_order: self" not in prompt  # a skill is not its own prerequisite
    assert "unknown tool 'no_such_tool'" in backend.requests[1].prompt


def test_write_skill_limits_tickets_shown_but_keeps_all_evidence() -> None:
    teacher, backend = _teacher()
    many = tuple(ticket(i, f"cancel order {i}") for i in range(10))
    group = Group(
        spec=TicketGroup.model_validate(_group("cancel_order", list(range(1, 11)))), tickets=many
    )
    skill = write_skill(teacher, group, CATALOG, max_tickets=3)
    assert "## Tickets this skill must handle (3)" in backend.requests[0].prompt
    assert len(skill.provenance.evidence) == 10


def test_write_skill_gives_up() -> None:
    world = WorldTeacher()
    world.always_invalid.add("cancel_order")
    teacher, backend = _teacher(world)
    group = Group(
        spec=TicketGroup.model_validate(_group("cancel_order", [1])), tickets=(TICKETS[0],)
    )
    with pytest.raises(RepairFailedError):
        write_skill(teacher, group, CATALOG, max_repairs=2)
    assert backend.tasks() == ["write_skill", "write_skill:repair", "write_skill:repair"]


def test_add_examples() -> None:
    skill = draft_to_skill(_draft(), "cancel_order", [TicketId("w001")])
    extra = [
        ticket(1, "please cancel my order"),
        ticket(2, "cancel it"),
        ticket(3, "new one"),
        ticket(4, "another"),
    ]
    enriched = add_examples(skill, extra, max_examples=3)
    assert enriched.scheduling.intent_examples == ("cancel it", "please cancel my order", "new one")
    assert enriched.provenance.evidence == ("w001", "w002", "w003", "w004")
    assert skill.scheduling.intent_examples == ("cancel it",)  # original untouched


def test_find_overlaps() -> None:
    embedder = KeywordEmbedder(VOCABULARY)
    a = draft_to_skill(
        SkillDraft.model_validate(simple_draft("cancel_order", ["cancel it"])), "cancel_order", []
    )
    b = draft_to_skill(
        SkillDraft.model_validate(simple_draft("cancel_order", ["cancel now"])), "cancel_again", []
    )
    c = draft_to_skill(
        SkillDraft.model_validate(simple_draft("track_refund", ["refund?"])), "track_refund", []
    )
    pairs = find_overlaps([a, b, c], embedder, threshold=0.9)
    assert [(x.skill_id, y.skill_id) for x, y, _ in pairs] == [("cancel_order", "cancel_again")]
    assert pairs[0][2] > 0.99
    everything = find_overlaps([a, b, c], embedder, threshold=-1)
    assert len(everything) == 3
    assert [s for _, _, s in everything] == sorted((s for _, _, s in everything), reverse=True)
    assert find_overlaps([a], embedder, threshold=0) == []


def test_decide_merge() -> None:
    world = WorldTeacher()
    world.merge_pairs.add(frozenset({"request_refund", "authenticate_customer"}))
    teacher, backend = _teacher(world)
    refund, auth = example_skill("request_refund"), example_skill("authenticate_customer")
    assert decide_merge(teacher, refund, auth).same_procedure
    assert not decide_merge(teacher, refund, example_skill("request_refund")).same_procedure
    assert backend.tasks() == ["merge_decision", "merge_decision"]


def _cancel_group(*numbers: int) -> Group:
    spec = TicketGroup(
        skill_id="cancel_order", name="Cancel", description="Cancel an order.", tickets=numbers
    )
    return Group(spec=spec, tickets=tuple(TICKETS[n - 1] for n in numbers))


def test_check_audit() -> None:
    assert check_audit(GroupAudit(misfits=(2,)), 3) == []
    assert check_audit(GroupAudit(), 3) == []
    assert check_audit(GroupAudit(misfits=(4,)), 3) == [
        "ticket number 4 does not exist (the group has 3 tickets)"
    ]
    assert check_audit(GroupAudit(misfits=(1, 2, 3)), 3) == [
        "at least one ticket must stay: the skill was defined from them"
    ]
    assert check_audit(GroupAudit(misfits=(1, 1)), 2) == []  # duplicates count once


def test_audit_group_returns_misfit_tickets_in_order() -> None:
    backend = FakeTeacherBackend([{"misfits": [2, 2], "reason": "refund is different"}])
    misfits = audit_group(Teacher(backend), _cancel_group(1, 2, 3))
    assert misfits == (TICKETS[1],)
    ((request, _),) = backend.requests
    assert request.task == "audit_group"
    assert "cancel_order: Cancel. Cancel an order." in request.prompt
    assert "2. where is my refund" in request.prompt


def test_audit_group_repairs_an_answer_that_empties_the_group() -> None:
    backend = FakeTeacherBackend([{"misfits": [1, 2]}, {"misfits": []}])
    assert audit_group(Teacher(backend), _cancel_group(1, 3)) == ()
    assert [r.task for r, _ in backend.requests] == ["audit_group", "audit_group:repair"]
    assert "at least one ticket must stay" in backend.requests[1][0].prompt


def test_place_leftovers() -> None:
    backend = FakeTeacherBackend(
        [
            {
                "groups": [
                    {
                        "skill_id": "track_refund",
                        "name": "Refund",
                        "description": "d",
                        "tickets": [1],
                    }
                ],
                "existing": [{"skill_id": "cancel_order", "tickets": [2]}],
            }
        ]
    )
    known = [("cancel_order", "Cancel", "Cancel an order.")]
    placed = place_leftovers(Teacher(backend), [TICKETS[1], TICKETS[2], TICKETS[3]], known)
    assert [(g.spec.skill_id, g.tickets) for g in placed.groups] == [
        ("track_refund", (TICKETS[1],))
    ]
    assert placed.existing == (("cancel_order", (TICKETS[2],)),)
    assert placed.unassigned == (TICKETS[3],)  # not mentioned: unassigned
    ((request, _),) = backend.requests
    assert request.task == "place_leftovers"
    assert "- cancel_order: Cancel. Cancel an order." in request.prompt


def test_place_leftovers_rejects_unknown_and_reused_ids() -> None:
    bad: JsonValue = {
        "groups": [{"skill_id": "cancel_order", "name": "C", "description": "d", "tickets": [1]}],
        "existing": [{"skill_id": "nope", "tickets": [2]}],
    }
    good: JsonValue = {"groups": [], "unassigned": [1, 2]}
    backend = FakeTeacherBackend([bad, good])
    known = [("cancel_order", "Cancel", "Cancel an order.")]
    placed = place_leftovers(Teacher(backend), TICKETS[:2], known)
    assert placed.unassigned == tuple(TICKETS[:2])
    repair_prompt = backend.requests[1][0].prompt
    assert "skill_id 'cancel_order' already exists" in repair_prompt
    assert "'existing' names unknown skill 'nope'" in repair_prompt


def test_check_split() -> None:
    def split(*numbers: int) -> RequestSplit:
        return RequestSplit(requests=tuple(TicketRequest(ticket=n, text="x") for n in numbers))

    assert check_split(split(1, 2, 2), 2) == []
    assert check_split(split(1, 3), 2) == [
        "ticket number 3 does not exist (there are 2 tickets)",
        "tickets without any request: [2]; list each at least once",
    ]


def test_split_keeps_single_requests_and_splits_compound_tickets() -> None:
    single = ticket(1, "please cancel my order")
    compound = ticket(2, "please cancel my order ; where is my refund").model_copy(
        update={"metadata": {"source": "t"}}
    )
    backend = FunctionTeacherBackend(WorldTeacher())
    requests = split_requests(Teacher(backend), [single, compound])
    assert requests[0] is single  # one request: the original ticket, untouched
    assert [(r.ticket_id, r.text) for r in requests[1:]] == [
        ("w002#r1", "please cancel my order"),
        ("w002#r2", "where is my refund"),
    ]
    assert requests[2].metadata == {"source": "t", PARENT: "w002"}
    assert [r.task for r in backend.requests] == ["split_requests"]


def test_imagined_requests_keep_the_first_distinct_messages_when_repairs_fail() -> None:
    too_many: JsonValue = {"messages": ["Cancel it", "cancel it ", "Refund me", "A human, please"]}
    backend = FakeTeacherBackend([too_many] * 4)  # never exactly 3 distinct messages
    requests = imagine_requests(Teacher(backend), "policy", CATALOG, 3)
    assert [r.text for r in requests] == ["Cancel it", "Refund me", "A human, please"]
    assert len(backend.requests) == 4  # the repairs were tried first
    too_few: JsonValue = {"messages": ["Cancel it", "cancel it", "Refund me"]}  # 2 distinct
    with pytest.raises(RepairFailedError, match="every message must be different"):
        imagine_requests(Teacher(FakeTeacherBackend([too_few] * 4)), "policy", CATALOG, 3)
    invalid: JsonValue = {"messages": [""]}  # breaks the schema: nothing to fall back on
    with pytest.raises(RepairFailedError):
        imagine_requests(Teacher(FakeTeacherBackend([invalid] * 4)), "policy", CATALOG, 1)


def test_split_works_in_batches_and_repairs_missing_tickets() -> None:
    world = WorldTeacher()
    world.split_misses_first = True
    backend = FunctionTeacherBackend(world)
    tickets = [ticket(i, f"cancel {i} ; refund {i}") for i in range(1, 4)]
    requests = split_requests(Teacher(backend), tickets, batch_size=2)
    assert len(requests) == 6
    tasks = [r.task for r in backend.requests]
    assert tasks.count("split_requests") == 2  # two batches
    assert "split_requests:repair" in tasks  # ticket 1 was missing at first


def test_imagined_requests_come_from_the_policy_and_tools_only() -> None:
    backend = FakeTeacherBackend(
        [
            {"messages": ["Cancel my order 12", "cancel my order 12 "]},  # a duplicate, one short
            {"messages": ["Cancel my order 12", "Where is my refund?", "I want a human"]},
        ]
    )
    requests = imagine_requests(Teacher(backend), "Refunds take 5 days.", CATALOG, 3)
    assert [(r.ticket_id, r.text) for r in requests] == [
        ("imagined-001", "Cancel my order 12"),
        ("imagined-002", "Where is my refund?"),
        ("imagined-003", "I want a human"),
    ]
    first, repair = (request for request, _ in backend.requests)
    assert first.task == "imagine_requests"
    assert "Refunds take 5 days." in first.prompt
    assert all(tool.name in first.prompt for tool in CATALOG.tools)
    assert "Write exactly 3 customer messages." in first.prompt
    assert "write exactly 3 messages; you wrote 2" in repair.prompt
    assert "appears 2 times; every message must be different" in repair.prompt
    with pytest.raises(ValueError, match="at least 1"):
        imagine_requests(Teacher(backend), "policy", CATALOG, 0)
    another = FakeTeacherBackend([{"messages": ["Cancel it"]}])
    imagine_requests(Teacher(another), "Refunds take 5 days.", CATALOG, 1, seed=2)
    ((request, _),) = another.requests
    assert "This is independent set number 3: write it afresh." in request.prompt
