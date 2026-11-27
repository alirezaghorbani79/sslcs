import pytest
from pydantic import JsonValue

from sslcs.application.repair import RepairFailedError
from sslcs.application.teacher import Teacher
from sslcs.baselines.llm_grouping import (
    TASK,
    IntentGroup,
    IntentGrouping,
    check_grouping,
    group_by_intent,
    grouping_prompt,
    grouping_units,
)
from tests.application.induction.world import WorldTeacher, ticket
from tests.fakes import FakeTeacherBackend, FunctionTeacherBackend

TICKETS = [
    ticket(1, "please cancel my order"),
    ticket(2, "where is my refund"),
    ticket(3, "cancel the order asap"),
    ticket(4, "hello?"),
    ticket(5, "cancel the order asap"),
]


def test_groups_follow_the_answer_and_unmentioned_messages_are_unassigned() -> None:
    backend = FakeTeacherBackend(
        [
            {
                "groups": [
                    {"name": "cancel", "messages": [1, 3, 5]},
                    {"name": "refund", "messages": [2]},
                ]
            }
        ]
    )
    grouping = group_by_intent(Teacher(backend), TICKETS)
    assert [(name, [t.ticket_id for t in members]) for name, members in grouping.groups] == [
        ("cancel", ["w001", "w003", "w005"]),
        ("refund", ["w002"]),
    ]
    assert [t.ticket_id for t in grouping.unassigned] == ["w004"]
    (request, _schema) = backend.requests[0]
    assert request.task == TASK
    assert "1. please cancel my order" in request.prompt
    assert "procedure" not in (request.system + request.prompt).lower()  # intent, not procedure
    assert "skill" not in (request.system + request.prompt).lower()


def test_invalid_answers_are_repaired_with_the_problems_listed() -> None:
    backend = FakeTeacherBackend(
        [
            {"groups": [{"name": "a", "messages": [1, 1, 9]}]},
            {"groups": [{"name": "a", "messages": [1]}], "unassigned": [2, 3, 4, 5]},
        ]
    )
    grouping = group_by_intent(Teacher(backend), TICKETS)
    assert len(grouping.groups) == 1
    repair = backend.requests[1][0]
    assert repair.task == f"{TASK}:repair"
    assert "message number 9 does not exist (there are 5 messages)" in repair.prompt
    assert "message 1 appears 2 times" in repair.prompt
    invalid: JsonValue = {"groups": [{"name": "a", "messages": [7]}]}
    failing = FakeTeacherBackend([invalid, invalid])
    with pytest.raises(RepairFailedError):
        group_by_intent(Teacher(failing), TICKETS, max_repairs=1)


def test_check_grouping_counts_unassigned_messages_too() -> None:
    answer = IntentGrouping(groups=(IntentGroup(name="a", messages=(1, 2)),), unassigned=(2,))
    assert check_grouping(answer, 2) == [
        "message 2 appears 2 times; each message may appear at most once"
    ]


def test_units_carry_the_tickets_and_the_group_name() -> None:
    grouping = group_by_intent(Teacher(FunctionTeacherBackend(WorldTeacher())), TICKETS)
    units, evidence = grouping_units(grouping, prefix="llm-")
    assert [u.unit_id for u in units] == ["llm-000", "llm-001"]
    cancel = units[0]
    assert cancel.texts == ("please cancel my order", "cancel the order asap")  # duplicates once
    assert cancel.summary == "cancel order"
    assert evidence == {"llm-000": ["w001", "w003", "w005"], "llm-001": ["w002"]}


def test_prompt_numbers_every_message() -> None:
    assert grouping_prompt(["a", "b"]).splitlines()[:3] == ["## Messages (2)", "1. a", "2. b"]
