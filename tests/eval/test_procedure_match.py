import pytest

from sslcs.domain.skill import Skill
from sslcs.eval import procedure_match
from sslcs.eval.procedure_match import (
    FixedProcedure,
    GoldTask,
    SkillGraph,
    TaskMatch,
    match_task,
    ordered_prefix,
    summarise,
)
from tests.helpers import example_data, example_skill, scene

HANDOFF = "transfer_to_human_agents"


def _refund() -> SkillGraph:
    """get_order -> refund_api -> (fail) hand-over; or decline without a refund."""
    return SkillGraph(example_skill("request_refund"), handoff=HANDOFF)


def _retrying_refund() -> SkillGraph:
    """As ``_refund``, but a failed refund can be retried after asking the customer (a loop)."""
    data = example_data("request_refund")
    data["skill_id"] = "retry_refund"
    recover = scene(data, "S_RECOVER")
    recover["entry_step"] = "ask_retry"
    recover["steps"] = [
        {
            "step_id": "ask_retry",
            "act": "ASK_CUSTOMER",
            "instruction": "Ask whether to try the refund again.",
            "outputs": ["retry"],
            "next": [
                {"when": "$retry == true", "to": "YIELD_SUCCESS"},
                {"to": "escalate_refund_failure"},
            ],
        },
        {
            "step_id": "escalate_refund_failure",
            "act": "ESCALATE",
            "queue": "billing",
            "instruction": "Hand over.",
        },
    ]
    recover["on_success"] = "S_REFUND"
    return SkillGraph(Skill.model_validate(data), handoff=HANDOFF)


def _authenticate() -> SkillGraph:
    return SkillGraph(example_skill("authenticate_customer"), handoff=HANDOFF)


def test_tools_are_those_some_walk_produces() -> None:
    assert _refund().tools() == {"get_order", "refund_api", HANDOFF}
    assert _authenticate().tools() == {"find_customer_by_email"}


def test_reach_matches_the_longest_gold_prefix_of_some_walk() -> None:
    refund = _refund()
    assert refund.reach(["refund_api"]) == 1
    assert refund.reach(["get_order", "refund_api", HANDOFF]) == 3  # refund fails, hand over
    assert refund.reach([HANDOFF, "refund_api"]) == 1  # a hand-over ends the skill
    assert refund.reach(["refund_api", "refund_api"]) == 1  # no loop: one refund at most
    assert refund.reach(["cancel_order"]) == 0
    assert refund.reach(["refund_api", "x"], start=2) == 2  # already complete
    retrying = _retrying_refund()
    assert retrying.reach(["refund_api", "refund_api", "refund_api"]) == 3  # loops terminate


def test_requests_chain_in_order_and_oracle_routing_takes_the_best_skill() -> None:
    refund, auth = _refund(), _authenticate()
    gold = ["find_customer_by_email", "refund_api"]
    assert ordered_prefix([[auth], [refund]], gold) == 2
    assert ordered_prefix([[refund], [auth]], gold) == 1  # wrong order: the refund is lost
    assert ordered_prefix([[refund, auth], [refund, auth]], gold) == 2
    assert ordered_prefix([[]], gold) == 0


def test_match_task_scores_routing_and_the_oracle() -> None:
    graphs = {"request_refund": _refund(), "authenticate_customer": _authenticate()}
    task = GoldTask(
        task_id="7",
        requests=("who am i", "refund order 5"),
        writes=("refund_api",),
        reads=("find_customer_by_email", "get_order", "get_user"),
    )
    wrong = match_task(task, ["authenticate_customer", "authenticate_customer"], graphs)
    assert (wrong.ordered, wrong.write_recall, wrong.oracle_ordered) == (0, 0.0, 1)
    assert not wrong.complete
    assert wrong.read_recall == round(1 / 3, 4)
    right = match_task(task, ["authenticate_customer", "request_refund"], graphs)
    assert (right.ordered, right.write_recall, right.read_recall) == (1, 1.0, round(2 / 3, 4))
    assert right.complete
    with pytest.raises(ValueError, match="one routed skill per request"):
        match_task(task, ["request_refund"], graphs)


def test_summary_averages_over_tasks_with_writes() -> None:
    def match(task_id: str, writes: int, ordered: int, oracle: int) -> TaskMatch:
        return TaskMatch(
            task_id=task_id,
            routed=("a",),
            writes=("w",) * writes,
            ordered=ordered,
            write_recall=1.0 if ordered else 0.0,
            read_recall=0.5,
            oracle_ordered=oracle,
        )

    scores = summarise([match("1", 2, 2, 2), match("2", 2, 1, 2), match("3", 0, 0, 0)])
    assert (scores.tasks, scores.with_writes) == (3, 2)
    assert (scores.complete, scores.ordered) == (0.5, 0.75)
    assert (scores.oracle_complete, scores.oracle_ordered) == (1.0, 1.0)
    assert scores.read_recall == 0.5  # over every task
    empty = summarise([])
    assert (empty.tasks, empty.complete) == (0, 0.0)


def test_a_step_that_ends_the_skill_directly_ends_the_walk() -> None:
    from sslcs.application.induction.models import SkillDraft  # noqa: PLC0415
    from sslcs.application.induction.steps import draft_to_skill  # noqa: PLC0415
    from tests.application.induction.world import chain_draft  # noqa: PLC0415

    draft = chain_draft("ends early", ["t1", "t2"], [])
    first = draft["structure"]["scenes"][0]["steps"][0]
    first["next"] = [{"to": "look_1", "when": "exists($record_0)"}, {"to": "END_FAIL"}]
    skill = draft_to_skill(SkillDraft.model_validate(draft), "ends_early", ())
    graph = SkillGraph(skill, handoff="hand-over")
    assert graph.reach(["t1", "t2"]) == 2
    assert graph.reach(["t1", "t3"]) == 1  # the END_FAIL branch stops after t1


def test_a_skill_that_ends_from_a_step_renders() -> None:
    from sslcs.application.induction.models import SkillDraft  # noqa: PLC0415
    from sslcs.application.induction.steps import draft_to_skill  # noqa: PLC0415
    from sslcs.domain.render import to_markdown  # noqa: PLC0415
    from tests.application.induction.world import chain_draft  # noqa: PLC0415

    draft = chain_draft("ends early", ["t1"], [])
    draft["structure"]["scenes"][0]["steps"][0]["next"] = [{"to": "END_SUCCESS"}]
    skill = draft_to_skill(SkillDraft.model_validate(draft), "ends_early", ())
    assert "--> END_SUCCESS" in to_markdown(skill)


def _chain_skill(skill_id: str, tools: list[str], *, skippable_second: bool = False) -> Skill:
    from sslcs.application.induction.models import SkillDraft  # noqa: PLC0415
    from sslcs.application.induction.steps import draft_to_skill  # noqa: PLC0415
    from tests.application.induction.world import chain_draft  # noqa: PLC0415

    draft = chain_draft(skill_id, tools, [])
    if skippable_second:  # the first step may jump straight to the reply
        first = draft["structure"]["scenes"][0]["steps"][0]
        first["next"] = [{"to": "look_1", "when": "exists($record_0)"}, {"to": "reply"}]
    return draft_to_skill(SkillDraft.model_validate(draft), skill_id, ())


def test_exact_needs_the_gold_sequence_without_extra_tools() -> None:
    from sslcs.eval.procedure_match import exact_chain  # noqa: PLC0415

    graph = SkillGraph(_chain_skill("s", ["t1", "t2", "t3"]), handoff="hand-over")
    assert graph.reach(["t1", "t3"]) == 2  # complete: t1 and t3 appear in order
    assert graph.ends(["t1", "t3"]) == frozenset()  # but every walk also calls t2
    assert graph.ends(["t1", "t2", "t3"]) == frozenset({3})
    assert not exact_chain([[graph]], ["t1", "t3"])
    assert exact_chain([[graph]], ["t1", "t2", "t3"])
    branching = SkillGraph(
        _chain_skill("b", ["t1", "t2"], skippable_second=True), handoff="hand-over"
    )
    assert branching.ends(["t1"]) == frozenset({1})  # the branch that skips t2
    assert branching.ends(["t1", "t2"]) == frozenset({1, 2})  # either branch; exact needs 2
    fixed = FixedProcedure(["t1", "t2"])
    assert fixed.ends(["t1", "t2", "t9"]) == frozenset({2})
    assert fixed.ends(["t1", "t9"]) == frozenset()
    assert exact_chain([[fixed], [branching]], ["t1", "t2", "t1"])  # two requests, chained
    assert not exact_chain([[fixed], [branching]], ["t1", "t2", "t9"])


def test_match_task_and_summary_report_exact() -> None:
    graph = SkillGraph(_chain_skill("s", ["t1", "t2", "t3"]), handoff="hand-over")
    loose = match_task(
        GoldTask(task_id="a", requests=("r",), writes=("t1", "t3"), reads=()), ["s"], {"s": graph}
    )
    strict = match_task(
        GoldTask(task_id="b", requests=("r",), writes=("t1", "t2", "t3"), reads=()),
        ["s"],
        {"s": graph},
    )
    assert (loose.complete, loose.exact, loose.oracle_exact) == (True, False, False)
    assert (strict.complete, strict.exact, strict.oracle_exact) == (True, True, True)
    scores = summarise([loose, strict])
    assert (scores.complete, scores.exact, scores.oracle_exact) == (1.0, 0.5, 0.5)


def test_fewest_extras_names_the_actions_a_walk_adds() -> None:
    graph = SkillGraph(_chain_skill("s", ["t1", "t2", "t3"]), handoff="hand-over")
    assert graph.fewest_extras(["t1", "t3"]) == (("t2", 1),)  # t2 forced after the agent's t1
    assert graph.fewest_extras(["t1", "t2", "t3"]) == ()
    assert graph.fewest_extras(["t3", "t1"]) is None  # no walk reproduces it at all
    branching = SkillGraph(
        _chain_skill("b", ["t1", "t2"], skippable_second=True), handoff="hand-over"
    )
    assert branching.fewest_extras(["t1"]) == ()  # the branch skipping t2 needs no extra


def test_walks_list_a_skills_action_paths_shortest_first() -> None:
    chain = SkillGraph(_chain_skill("s", ["t1", "t2", "t3"]), handoff="hand-over")
    assert chain.walks() == (("t1", "t2", "t3"),)
    branching = SkillGraph(
        _chain_skill("b", ["t1", "t2"], skippable_second=True), handoff="hand-over"
    )
    assert branching.walks() == (("t1",), ("t1", "t2"))
    assert branching.walks(limit=1) == (("t1",),)


def test_walk_conditions_list_every_way_to_reach_a_path() -> None:
    graph = _refund()
    conditions = graph.walk_conditions()
    assert tuple(conditions) == graph.walks()
    decline = conditions[("get_order",)]
    # declining follows either fallback: no order found, or an order not eligible for a refund
    assert decline == (
        ("exists($order_id)", "exists($order)", "otherwise"),
        ("exists($order_id)", "otherwise"),
    )
    eligible = '$order.status == "delivered" and $order.days_since_delivery <= 30'
    assert all(eligible in alternative for alternative in conditions[("get_order", "refund_api")])
    chain = SkillGraph(_chain_skill("s", ["t1", "t2", "t3"]), handoff="hand-over")
    assert chain.walk_conditions() == {("t1", "t2", "t3"): ((),)}  # no branch, nothing to decide
    branching = SkillGraph(
        _chain_skill("b", ["t1", "t2"], skippable_second=True), handoff="hand-over"
    )
    assert branching.walk_conditions() == {
        ("t1",): (("otherwise",),),
        ("t1", "t2"): (("exists($record_0)",),),
    }


def test_branches_to_one_step_merge_and_redundant_alternatives_drop() -> None:
    a, b = ("s", "a"), ("s", "b")
    merge = procedure_match._merge_branches  # pyright: ignore[reportPrivateUsage]
    assert merge([a, a], [("x", "x"), ("o@s/1", "otherwise")]) == [("", ""), ("", "")]
    assert merge([a, b, a], [("x", "x"), ("y", "y"), ("o@s/1", "otherwise")]) == [
        ("x or o@s/1", "x or otherwise"),
        ("y", "y"),
        ("x or o@s/1", "x or otherwise"),
    ]
    minimal = procedure_match._minimal  # pyright: ignore[reportPrivateUsage]
    x, y, o1, o2 = ("x", "x"), ("y", "y"), ("o@1", "otherwise"), ("o@2", "otherwise")
    assert minimal([(x, y), (y, x), (x,)]) == (("x",),)  # repeats and supersets go
    assert minimal([(x, o1), (x, o2)]) == (("x", "otherwise"), ("x", "otherwise"))  # two fallbacks
    assert minimal([(x,), ()]) == ((),)  # an unconditional way absorbs the rest
