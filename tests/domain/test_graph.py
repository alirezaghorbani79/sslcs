"""One test case per issue code, each built by mutating the valid refund example."""

from collections.abc import Callable

import pytest

from sslcs.domain.graph import IssueCode, Severity
from tests.helpers import Data, codes, example_data, layer_issues, scene, step


def test_examples_have_no_issues() -> None:
    assert layer_issues(example_data("request_refund")) == []
    assert layer_issues(example_data("authenticate_customer")) == []


def _dup_scene(d: Data) -> None:
    d["structure"]["scenes"].append(scene(d, "S_DECLINE"))


def _reserved(d: Data) -> None:
    scene(d, "S_DECLINE")["entry_step"] = "END_FAIL"
    step(d, "explain_decline")["step_id"] = "END_FAIL"


def _orphan_scene(d: Data) -> None:
    d["structure"]["scenes"].append(
        {
            "scene_id": "S_ORPHAN",
            "type": "FINALIZE",
            "goal": "never reached",
            "entry_step": "orphan",
            "steps": [
                {
                    "step_id": "orphan",
                    "act": "RESPOND",
                    "instruction": "x",
                    "next": [{"to": "YIELD_SUCCESS"}],
                }
            ],
            "on_success": "END_SUCCESS",
        }
    )


def _orphan_step(d: Data) -> None:
    scene(d, "S_CONFIRM")["steps"].append(
        {
            "step_id": "orphan",
            "act": "RESPOND",
            "instruction": "x",
            "next": [{"to": "YIELD_SUCCESS"}],
        }
    )


def _no_success(d: Data) -> None:
    scene(d, "S_CONFIRM")["on_success"] = "END_FAIL"
    scene(d, "S_DECLINE")["on_success"] = "END_FAIL"


def _set(path: Callable[[Data], Data], key: str, value: object) -> Callable[[Data], None]:
    def mutate(d: Data) -> None:
        path(d)[key] = value

    return mutate


def _delete(path: Callable[[Data], Data], key: str) -> Callable[[Data], None]:
    def mutate(d: Data) -> None:
        del path(d)[key]

    return mutate


def _st(step_id: str) -> Callable[[Data], Data]:
    return lambda d: step(d, step_id)


def _sc(scene_id: str) -> Callable[[Data], Data]:
    return lambda d: scene(d, scene_id)


def _struct(d: Data) -> Data:
    return d["structure"]


def _sched(d: Data) -> Data:
    return d["scheduling"]


def _policy(d: Data) -> Data:
    return d["policy"]


def _first_rule(d: Data) -> Data:
    return d["policy"]["escalation_rules"][0]


def _first_invariant(d: Data) -> Data:
    return d["policy"]["invariants"][0]


E, W = Severity.ERROR, Severity.WARNING

ORDER_ID = {"name": "order_id", "type": "identifier", "description": "dup"}
EFFECT = {"tool": "refund_api", "irreversible": True, "description": "dup"}

CASES: list[tuple[str, Callable[[Data], None], IssueCode, Severity]] = [
    ("duplicate scene", _dup_scene, IssueCode.DUPLICATE_SCENE, E),
    ("duplicate step via scene", _dup_scene, IssueCode.DUPLICATE_STEP, E),
    ("reserved id", _reserved, IssueCode.RESERVED_ID, E),
    ("entry scene", _set(_struct, "entry_scene", "S_NOPE"), IssueCode.UNKNOWN_ENTRY_SCENE, E),
    ("entry step", _set(_sc("S_VERIFY"), "entry_step", "nope"), IssueCode.UNKNOWN_ENTRY_STEP, E),
    (
        "cross-scene step jump",
        _set(_st("extract_order"), "next", [{"to": "confirm_refund"}]),
        IssueCode.UNKNOWN_STEP_TARGET,
        E,
    ),
    ("scene target", _set(_sc("S_VERIFY"), "on_fail", "S_NOPE"), IssueCode.UNKNOWN_SCENE_TARGET, E),
    ("no transitions", _set(_st("confirm_refund"), "next", []), IssueCode.MISSING_TRANSITIONS, E),
    (
        "escalate with next",
        _set(_st("escalate_refund_failure"), "next", [{"to": "YIELD_FAIL"}]),
        IssueCode.ESCALATE_HAS_TRANSITIONS,
        E,
    ),
    (
        "escalate without queue",
        _delete(_st("escalate_refund_failure"), "queue"),
        IssueCode.ESCALATE_WITHOUT_QUEUE,
        E,
    ),
    (
        "queue on respond",
        _set(_st("confirm_refund"), "queue", "billing"),
        IssueCode.QUEUE_ON_NON_ESCALATE,
        E,
    ),
    ("lookup without tool", _delete(_st("lookup_order"), "tool"), IssueCode.TOOL_REQUIRED, E),
    ("tool on respond", _set(_st("confirm_refund"), "tool", "x"), IssueCode.TOOL_NOT_ALLOWED, E),
    ("ask without outputs", _set(_st("ask_order"), "outputs", []), IssueCode.OUTPUTS_REQUIRED, E),
    (
        "conditional last transition",
        _set(_st("lookup_order"), "next", [{"when": "exists($order)", "to": "YIELD_SUCCESS"}]),
        IssueCode.NO_FALLBACK_TRANSITION,
        W,
    ),
    (
        "transition after always",
        _set(_st("extract_order"), "next", [{"to": "lookup_order"}, {"to": "ask_order"}]),
        IssueCode.UNREACHABLE_TRANSITION,
        E,
    ),
    ("unreachable scene", _orphan_scene, IssueCode.UNREACHABLE_SCENE, W),
    ("unreachable step", _orphan_step, IssueCode.UNREACHABLE_STEP, W),
    ("no success path", _no_success, IssueCode.NO_SUCCESS_PATH, E),
    (
        "scene loop without recover",
        _set(_sc("S_CONFIRM"), "on_success", "S_ACQUIRE"),
        IssueCode.SCENE_CYCLE_WITHOUT_RECOVER,
        E,
    ),
    (
        "step self-loop without ask",
        _set(
            _st("check_eligibility"),
            "next",
            [{"when": "$order.total > 0", "to": "check_eligibility"}, {"to": "YIELD_SUCCESS"}],
        ),
        IssueCode.STEP_CYCLE_WITHOUT_ASK,
        E,
    ),
    (
        "undefined input",
        _set(_st("confirm_refund"), "inputs", ["ghost"]),
        IssueCode.UNDEFINED_VARIABLE,
        E,
    ),
    (
        "undefined in rule",
        _set(_first_rule, "when", "$ghost.x > 1"),
        IssueCode.UNDEFINED_VARIABLE,
        E,
    ),
    (
        "undefined in transition",
        _set(
            _st("lookup_order"),
            "next",
            [{"when": "exists($ghost)", "to": "YIELD_SUCCESS"}, {"to": "YIELD_FAIL"}],
        ),
        IssueCode.UNDEFINED_VARIABLE,
        E,
    ),
    (
        "entity required and optional",
        _set(_sched, "optional_entities", [ORDER_ID]),
        IssueCode.ENTITY_BOTH_REQUIRED_AND_OPTIONAL,
        E,
    ),
    (
        "duplicate entity",
        _set(_sched, "required_entities", [ORDER_ID, ORDER_ID]),
        IssueCode.DUPLICATE_ENTITY,
        E,
    ),
    (
        "self prerequisite",
        _set(_sched, "prerequisites", ["request_refund"]),
        IssueCode.SELF_PREREQUISITE,
        E,
    ),
    (
        "required entity never extracted",
        _set(
            _sched,
            "required_entities",
            [ORDER_ID, {"name": "email", "type": "email", "description": "e"}],
        ),
        IssueCode.REQUIRED_ENTITY_NEVER_BOUND,
        W,
    ),
    (
        "duplicate rule id",
        _set(_first_rule, "rule_id", "refund_only_delivered"),
        IssueCode.DUPLICATE_RULE,
        E,
    ),
    (
        "duplicate side effect",
        _set(_policy, "side_effects", [EFFECT, EFFECT]),
        IssueCode.DUPLICATE_SIDE_EFFECT,
        E,
    ),
    (
        "unused side effect",
        _set(_policy, "side_effects", [EFFECT, {**EFFECT, "tool": "ghost_tool"}]),
        IssueCode.UNUSED_SIDE_EFFECT,
        W,
    ),
    ("unused guard", _set(_first_invariant, "guards", ["ghost_tool"]), IssueCode.UNUSED_GUARD, E),
    (
        "undeclared side effect",
        _set(_policy, "side_effects", []),
        IssueCode.UNDECLARED_SIDE_EFFECT,
        W,
    ),
    ("risk understated", _set(_policy, "risk_level", "LOW"), IssueCode.RISK_UNDERSTATED, W),
]


@pytest.mark.parametrize(
    ("mutate", "code", "severity"),
    [pytest.param(m, c, s, id=name) for name, m, c, s in CASES],
)
def test_issue_detected(
    mutate: Callable[[Data], None], code: IssueCode, severity: Severity
) -> None:
    data = example_data("request_refund")
    mutate(data)
    issues = [i for i in layer_issues(data) if i.code is code]
    assert issues, f"expected {code}, got {codes(layer_issues(data))}"
    assert {i.severity for i in issues} == {severity}


def test_every_issue_code_is_covered() -> None:
    assert {code for _, _, code, _ in CASES} == set(IssueCode)


def test_scene_loop_through_recover_is_allowed() -> None:
    data = example_data("request_refund")
    recover = scene(data, "S_RECOVER")
    recover["steps"] = [
        {
            "step_id": "apologize_retry",
            "act": "RESPOND",
            "instruction": "Apologize and retry.",
            "next": [{"to": "YIELD_SUCCESS"}],
        }
    ]
    recover["entry_step"] = "apologize_retry"
    recover["on_success"] = "S_REFUND"
    assert IssueCode.SCENE_CYCLE_WITHOUT_RECOVER not in codes(layer_issues(data))


def test_step_loop_through_ask_is_allowed() -> None:
    # the example already loops extract_order -> ask_order -> extract_order
    assert IssueCode.STEP_CYCLE_WITHOUT_ASK not in codes(
        layer_issues(example_data("request_refund"))
    )


def test_all_problems_reported_at_once() -> None:
    data = example_data("request_refund")
    data["structure"]["entry_scene"] = "S_NOPE"
    step(data, "lookup_order").pop("tool")
    step(data, "confirm_refund")["inputs"] = ["ghost"]
    assert {
        IssueCode.UNKNOWN_ENTRY_SCENE,
        IssueCode.TOOL_REQUIRED,
        IssueCode.UNDEFINED_VARIABLE,
    } <= codes(layer_issues(data))


def test_issue_str_is_readable() -> None:
    data = example_data("request_refund")
    data["structure"]["entry_scene"] = "S_NOPE"
    (issue,) = [i for i in layer_issues(data) if i.code is IssueCode.UNKNOWN_ENTRY_SCENE]
    assert str(issue) == "[error] unknown_entry_scene at structure: unknown 'S_NOPE'"
