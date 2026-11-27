"""The guided agent inside τ-bench: τ-bench's own agent plus the skill catalog and skill tools."""

import importlib
from collections.abc import Callable
from typing import Any

import pytest

from sslcs.adapters.bench.tau_ssl_agent import (
    AGREED,
    ANNOUNCED,
    CONFIRM_QUESTION,
    EMPTY_NOTE,
    EMPTY_RETRIES,
    MAX_INTERNAL,
    MERGED,
    NO_POLICY,
    NOT_CONFIRMED,
    NOT_YET,
    NOTE,
    OPENED,
    PENDING,
    PLACEHOLDER,
    REOPENED,
    RETRY_TEMPERATURE,
    SAFE_REPLY,
    UNBACKED,
    UNCHANGED,
    UNGROUNDED,
    EmptyReply,
    Enforcement,
    SkillEvent,
    register,
    skill_tool,
    with_skills,
)
from sslcs.application.routing import SkillRouter
from sslcs.application.runtime.guide import SkillGuide
from sslcs.domain.render import to_prompt
from tests.fakes import KeywordEmbedder
from tests.helpers import example_skill

REFUND = example_skill("request_refund")
AUTH = example_skill("authenticate_customer")
LLM_AGENT: Any = importlib.import_module("tau2.agent.llm_agent")
MESSAGES: Any = importlib.import_module("tau2.data_model.message")
REGISTRY: Any = importlib.import_module("tau2.registry").registry


def _guide() -> SkillGuide:
    skills = [REFUND, AUTH]
    embedder = KeywordEmbedder(["refund", "money", "email", "account", "login"])
    return SkillGuide(skills, SkillRouter(skills, embedder))


class Model:
    """Scripted answers; records what the model was given."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = answers
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        answer = self.answers.pop(0)
        if isinstance(answer, str):
            return MESSAGES.AssistantMessage(role="assistant", content=answer)
        return MESSAGES.AssistantMessage(role="assistant", content="", tool_calls=answer)


def _call(name: str, call_id: str = "1", **arguments: Any) -> Any:
    return MESSAGES.ToolCall(id=call_id, name=name, arguments=arguments)


def _agent(
    monkeypatch: pytest.MonkeyPatch,
    model: Model,
    name: str,
    guide: Callable[[], SkillGuide] | None = _guide,
    **options: Any,
) -> Any:
    monkeypatch.setattr(LLM_AGENT, "generate", model)
    register(guide, name=name, **options)
    environment_tool: Any = importlib.import_module("tau2.environment.tool").as_tool(_lookup)
    return REGISTRY.get_agent_factory(name)(
        tools=[environment_tool], domain_policy="THE POLICY", llm="openai/m", llm_args={}
    )


def _lookup(order_id: str) -> str:
    """Look up an order.

    Args:
        order_id: The order id.
    """
    return order_id


def _user(text: str) -> Any:
    return MESSAGES.UserMessage(role="user", content=text)


def test_helpers() -> None:
    assert with_skills("SYSTEM", "") == "SYSTEM"
    assert with_skills("SYSTEM", "SKILLS") == "SYSTEM\n<skills>\nSKILLS\n</skills>"
    as_tool: Any = importlib.import_module("tau2.environment.tool").as_tool
    tool = skill_tool(as_tool, "skill_x", "Get the procedure for: x")
    assert tool.name == "skill_x"
    assert tool.openai_schema["function"]["description"] == "Get the procedure for: x"
    assert tool.openai_schema["function"]["parameters"]["properties"] == {}


def test_the_model_sees_the_catalog_opens_a_skill_and_then_acts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Model([[_call("skill_request_refund")], [_call("_lookup", "2", order_id="7")]])
    events: list[SkillEvent] = []
    agent = _agent(monkeypatch, model, "test_guided_open", events=events)
    state = agent.get_init_state()
    answer, state = agent.generate_next_message(_user("please refund order 7"), state)
    first, second = model.calls
    system = first["messages"][0].content
    assert "THE POLICY" in system
    assert "<skills>" in system
    # a fixed order, not the ranking: the prompt stays the same, so the server reuses it
    assert system.index("`skill_authenticate_customer`") < system.index("`skill_request_refund`")
    assert "Steps:" not in system  # only the scheduling layer
    assert [t.name for t in first["tools"]] == [
        "_lookup",
        "skill_authenticate_customer",
        "skill_request_refund",
    ]
    opened = second["messages"][-1]
    assert opened.role == "tool"
    assert opened.content == OPENED.format(skill="request_refund", text=to_prompt(REFUND))
    assert "changed nothing in the store" in opened.content
    assert [c.name for c in answer.tool_calls] == ["_lookup"]  # the real action goes out
    assert [m.role for m in state.messages] == ["user", "assistant", "tool", "assistant"]
    assert [(e.event, e.skills[0]) for e in events] == [
        ("ranked", "request_refund"),
        ("opened", "request_refund"),
    ]
    assert events[0].message == "please refund order 7"
    model.answers = ["Done?"]
    agent.generate_next_message(_user("my login fails"), state)
    assert model.calls[-1]["messages"][0].content == system  # the same prompt on every turn


def test_opening_and_acting_at_once_keeps_only_the_action(monkeypatch: pytest.MonkeyPatch) -> None:
    both = [_call("skill_request_refund"), _call("_lookup", "2", order_id="7")]
    agent = _agent(monkeypatch, Model([both]), "test_guided_both")
    answer, _ = agent.generate_next_message(_user("refund order 7"), agent.get_init_state())
    assert [c.name for c in answer.tool_calls] == ["_lookup"]


def test_a_model_that_keeps_opening_must_act(monkeypatch: pytest.MonkeyPatch) -> None:
    opens = [[_call("skill_request_refund", str(i))] for i in range(MAX_INTERNAL)]
    model = Model([*opens, "Let me help you."])
    events: list[SkillEvent] = []
    agent = _agent(monkeypatch, model, "test_guided_loop", events=events)
    answer, state = agent.generate_next_message(_user("refund"), agent.get_init_state())
    assert answer.content == "Let me help you."
    assert state.messages[2].content == OPENED.format(
        skill="request_refund", text=to_prompt(REFUND)
    )
    # opening it again is not kept: a note for the next call, then no skill tools this turn
    assert [m.role for m in state.messages] == ["user", "assistant", "tool", "assistant"]
    assert model.calls[2]["messages"][-1].content == NOTE + REOPENED.format(skill="request_refund")
    assert "skill_request_refund" in [t.name for t in model.calls[2]["tools"]]
    assert [t.name for t in model.calls[3]["tools"]] == ["_lookup"]  # withdrawn
    assert [t.name for t in model.calls[-1]["tools"]] == ["_lookup"]
    assert [e.event for e in events if e.event != "ranked"] == ["opened", *["reopened"] * 3]


def test_one_answer_may_open_a_new_skill_and_an_open_one(monkeypatch: pytest.MonkeyPatch) -> None:
    first = [_call("skill_request_refund", "a")]
    both = [_call("skill_request_refund", "b"), _call("skill_authenticate_customer", "c")]
    model = Model([first, both, "Your email, please?"])
    agent = _agent(monkeypatch, model, "test_guided_mixed")
    _, state = agent.generate_next_message(_user("refund"), agent.get_init_state())
    kept = state.messages[3]
    assert [c.id for c in kept.tool_calls] == ["c"]  # only the new skill's call is kept
    assert state.messages[4].content.startswith("Procedure `authenticate_customer`")
    assert model.calls[2]["messages"][-1].content == NOTE + REOPENED.format(skill="request_refund")


def test_without_skills_and_policy_the_agent_is_the_no_knowledge_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Model(["How can I help?"])
    agent = _agent(monkeypatch, model, "test_guided_none", guide=None, policy=False)
    tool = MESSAGES.ToolMessage(id="9", role="tool", content="{}", requestor="assistant")
    multi = MESSAGES.MultiToolMessage(role="tool", tool_messages=[tool])
    state = agent.get_init_state()
    state.messages.append(
        MESSAGES.AssistantMessage(
            role="assistant", content="", tool_calls=[_call("_lookup", "9", order_id="1")]
        )
    )
    answer, state = agent.generate_next_message(multi, state)
    assert answer.content == "How can I help?"
    (call,) = model.calls
    system = call["messages"][0].content
    assert NO_POLICY in system
    assert "THE POLICY" not in system
    assert "<skills>" not in system
    assert [t.name for t in call["tools"]] == ["_lookup"]
    assert state.messages[-2].role == "tool"


def test_an_empty_answer_is_retried_then_nudged_then_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Model(["", "", "here you go"])
    empties: list[EmptyReply] = []
    agent = _agent(monkeypatch, model, "test_guided_retry", empties=empties)
    agent.llm_args = {"temperature": 0.0}
    answer, state = agent.generate_next_message(_user("please refund"), agent.get_init_state())
    assert answer.content == "here you go"
    assert [c["temperature"] for c in model.calls] == [0.0, RETRY_TEMPERATURE, RETRY_TEMPERATURE]
    assert [m.content for m in state.messages] == ["please refund", "here you go"]
    assert [(e.turn, e.attempt, e.messages) for e in empties] == [(1, 1, 1), (1, 2, 1)]
    assert empties[0].prompt_chars > 100
    assert empties[0].raw == ""  # the scripted model returns no raw API data

    # still empty after the sampled retries: one more try with a note, then a safe reply
    model.answers = [""] * (EMPTY_RETRIES + 2)
    model.calls.clear()
    tool = MESSAGES.ToolMessage(id="1", role="tool", content="{}", requestor="assistant")
    reply, state = agent.generate_next_message(tool, state)
    assert reply.content == SAFE_REPLY  # the conversation goes on instead of crashing
    nudged = model.calls[-1]["messages"]
    assert (nudged[-1].role, nudged[-1].content) == ("user", NOTE + EMPTY_NOTE)  # at the end
    assert all(NOTE not in str(m.content) for m in state.messages)  # and not kept
    assert len(empties) == 2 + EMPTY_RETRIES + 1


def test_the_raw_answer_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    def empty_with_raw(**kwargs: Any) -> Any:
        message = MESSAGES.AssistantMessage(role="assistant", content="")
        message.raw_data = {
            "choices": [{"finish_reason": "stop", "message": {"content": "<tool_call>{bad"}}]
        }
        return message

    monkeypatch.setattr(LLM_AGENT, "generate", empty_with_raw)
    empties: list[EmptyReply] = []
    register(_guide, name="test_guided_raw", empties=empties)
    agent = REGISTRY.get_agent_factory("test_guided_raw")(
        tools=[], domain_policy="P", llm="openai/m", llm_args={}
    )
    reply, _ = agent.generate_next_message(_user("refund please"), agent.get_init_state())
    assert reply.content == SAFE_REPLY
    assert '"finish_reason": "stop"' in empties[0].raw
    assert "<tool_call>{bad" in empties[0].raw


class Judge:
    def __init__(self, verdict: bool) -> None:
        self.verdict = verdict
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, action: str, agent_message: str, customer_reply: str) -> bool:
        self.calls.append((action, agent_message, customer_reply))
        return self.verdict


def _write(call_id: str = "w") -> Any:
    return _call("_lookup", call_id, order_id="#W1")  # stands in for an account-changing tool


def _enforced(judge: Judge) -> Enforcement:
    return Enforcement(tools=frozenset({"_lookup"}), judge=judge)


def test_an_unconfirmed_change_never_reaches_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model([[_write()], "I will return the mouse from order #W1. Shall I proceed?"])
    events: list[SkillEvent] = []
    judge = Judge(verdict=True)
    agent = _agent(monkeypatch, model, "test_guard_block", enforce=_enforced(judge), events=events)
    answer, state = agent.generate_next_message(_user("return my mouse"), agent.get_init_state())
    assert answer.content == "I will return the mouse from order #W1. Shall I proceed?"
    assert judge.calls == []  # nothing was said yet: no confirmation possible, no judge call
    notice = state.messages[2]
    assert notice.role == "tool"
    assert notice.content == NOT_CONFIRMED.format(tool="_lookup")
    assert [(e.event, e.skills[0]) for e in events if e.event != "ranked"] == [
        ("blocked", "_lookup")
    ]


def test_a_confirmed_change_goes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = Judge(verdict=True)
    model = Model([[_write()]])
    agent = _agent(monkeypatch, model, "test_guard_pass", enforce=_enforced(judge))
    state = agent.get_init_state()
    state.messages += [
        _user("return my mouse"),
        MESSAGES.AssistantMessage(role="assistant", content="Return the mouse from #W1?"),
    ]
    answer, _ = agent.generate_next_message(_user("Yes, go ahead"), state)
    assert [c.name for c in answer.tool_calls] == ["_lookup"]
    assert judge.calls == [
        ('_lookup({"order_id": "#W1"})', "Return the mouse from #W1?", "Yes, go ahead")
    ]


def test_a_correction_is_not_a_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    judge = Judge(verdict=False)
    both = [_write(), _call("other", "o")]
    model = Model([both, "Sorry - only the mouse then?"])
    agent = _agent(monkeypatch, model, "test_guard_correct", guide=None, enforce=_enforced(judge))
    state = agent.get_init_state()
    state.messages.append(
        MESSAGES.AssistantMessage(role="assistant", content="Return mouse and keyboard?")
    )
    answer, state = agent.generate_next_message(_user("No, only the mouse"), state)
    assert answer.content == "Sorry - only the mouse then?"
    notices = [m.content for m in state.messages if m.role == "tool"]
    assert notices[0] == NOT_CONFIRMED.format(tool="_lookup")
    assert notices[1].startswith("Not executed: it was sent together with an action that was")


def test_a_model_that_insists_gets_the_question_asked_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Model([[_write(str(i))] for i in range(MAX_INTERNAL + 1)])
    agent = _agent(monkeypatch, model, "test_guard_insist", enforce=_enforced(Judge(False)))
    answer, _ = agent.generate_next_message(_user("return it"), agent.get_init_state())
    assert answer.content == CONFIRM_QUESTION.format(actions='_lookup({"order_id": "#W1"})')
    assert [t.name for t in model.calls[-1]["tools"]] == ["_lookup"]  # skill tools withdrawn


def _exchange(order_id: str, item_ids: list[str]) -> str:
    """Exchange items.

    Args:
        order_id: The order id, such as '#W0000000'.
        item_ids: The item ids, each such as '1008292230'.
    """
    return order_id


def test_identifiers_are_normalised_and_copied_examples_turned_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied = [_call("_exchange", "x", order_id="W1234567", item_ids=["1008292230"])]
    fixed = [_call("_exchange", "y", order_id="W1234567", item_ids=["5555555555"])]
    model = Model([copied, fixed])
    monkeypatch.setattr(LLM_AGENT, "generate", model)
    events: list[SkillEvent] = []
    register(None, name="test_guided_hygiene", events=events)
    tool: Any = importlib.import_module("tau2.environment.tool").as_tool(_exchange)
    agent = REGISTRY.get_agent_factory("test_guided_hygiene")(
        tools=[tool], domain_policy="P", llm="openai/m", llm_args={}
    )
    request = _user("exchange item 5555555555 of order W1234567")
    answer, state = agent.generate_next_message(request, agent.get_init_state())
    (call,) = answer.tool_calls
    assert call.arguments == {"order_id": "#W1234567", "item_ids": ["5555555555"]}  # with '#'
    notice = state.messages[2].content
    assert notice == PLACEHOLDER.format(tool="_exchange", values="item_ids='1008292230'")
    assert [(e.event, e.skills[0]) for e in events] == [("placeholder", "_exchange")]


def _find(email: str) -> str:
    """Find a user by email.

    Args:
        email: The email of the user, such as 'something@example.com'.
    """
    return email


def _swap(order_id: str, item_ids: list[str], new_item_ids: list[str]) -> str:
    """Swap items.

    Args:
        order_id: The order id, such as '#W0000000'.
        item_ids: The item ids, each such as '1008292230'.
        new_item_ids: The new item ids, each such as '1008292230'.
    """
    return order_id


def _tool_agent(
    monkeypatch: pytest.MonkeyPatch, model: Model, name: str, *tools: Any, **options: Any
) -> Any:
    monkeypatch.setattr(LLM_AGENT, "generate", model)
    register(None, name=name, **options)
    as_tool: Any = importlib.import_module("tau2.environment.tool").as_tool
    return REGISTRY.get_agent_factory(name)(
        tools=[as_tool(t) for t in tools], domain_policy="P", llm="openai/m", llm_args={}
    )


def _result(call_id: str, content: str, *, error: bool = False) -> Any:
    return MESSAGES.ToolMessage(
        id=call_id, role="tool", content=content, requestor="assistant", error=error
    )


def test_an_identifier_nobody_gave_is_turned_back(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model([[_call("_find", "a", email="user@example.com")], "What is your email?"])
    events: list[SkillEvent] = []
    agent = _tool_agent(monkeypatch, model, "test_grounded", _find, events=events)
    answer, state = agent.generate_next_message(_user("I want a return"), agent.get_init_state())
    assert answer.content == "What is your email?"
    assert state.messages[2].content == UNGROUNDED.format(
        tool="_find", values="email='user@example.com'"
    )
    assert [e.event for e in events] == ["ungrounded"]

    # the customer's own address goes through (in any case); so does an id a tool returned
    model.answers = [[_call("_find", "b", email="ana.lee@mail.com")]]
    answer, state = agent.generate_next_message(_user("It's Ana.Lee@mail.com."), state)
    assert [c.arguments for c in answer.tool_calls] == [{"email": "ana.lee@mail.com"}]
    model.answers = [
        [_call("_swap", "c", order_id="#W1234567", item_ids=["5"], new_item_ids=["6"])]
    ]
    answer, state = agent.generate_next_message(
        _result("b", '{"orders": ["#W1234567"], "items": ["5", "6"]}'), state
    )
    assert [c.name for c in answer.tool_calls] == ["_swap"]  # unknown tool here: not checked


def test_merged_and_unchanged_ids_are_turned_back(monkeypatch: pytest.MonkeyPatch) -> None:
    both = [_call("_swap", "m", order_id="#W1111111,#W2222222", item_ids=["5"], new_item_ids=["6"])]
    same = [_call("_swap", "s", order_id="#W1111111", item_ids=["5"], new_item_ids=["5"])]
    model = Model([both, same, "Which variant would you like?"])
    events: list[SkillEvent] = []
    agent = _tool_agent(monkeypatch, model, "test_merged", _swap, events=events)
    request = _user("Swap item 5 in #W1111111 and #W2222222 for item 6")
    answer, state = agent.generate_next_message(request, agent.get_init_state())
    assert answer.content == "Which variant would you like?"
    notices = [m.content for m in state.messages if m.role == "tool"]
    assert notices == [
        MERGED.format(tool="_swap", values="order_id='#W1111111,#W2222222'"),
        UNCHANGED.format(tool="_swap", values="'5'"),
    ]
    assert [e.event for e in events] == ["merged", "unchanged"]


def test_a_reply_that_reports_a_change_no_tool_made_is_not_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Model(["Your order has been cancelled.", "Shall I cancel order #W1? (yes/no)"])
    events: list[SkillEvent] = []
    agent = _agent(
        monkeypatch,
        model,
        "test_unbacked",
        guide=None,
        enforce=_enforced(Judge(True)),
        events=events,
    )
    answer, state = agent.generate_next_message(_user("cancel #W1"), agent.get_init_state())
    assert answer.content == "Shall I cancel order #W1? (yes/no)"
    note = model.calls[1]["messages"][-1]
    assert note.content == NOTE + UNBACKED.format(kinds="cancel")
    assert [m.content for m in state.messages] == ["cancel #W1", answer.content]  # never kept
    assert [(e.event, e.skills[0]) for e in events] == [("unbacked", "cancel")]

    # after a change that succeeded, a general report is true
    model.answers = ["All your requests have been processed."]
    state.messages += [
        MESSAGES.AssistantMessage(role="assistant", content="", tool_calls=[_write("w")]),
    ]
    answer, _ = agent.generate_next_message(_result("w", "{}"), state)
    assert answer.content == "All your requests have been processed."


def test_a_model_that_keeps_reporting_a_false_change_asks_instead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Model(["It has been processed."] * (MAX_INTERNAL + 1))
    agent = _agent(
        monkeypatch, model, "test_unbacked_insist", guide=None, enforce=_enforced(Judge(True))
    )
    state = agent.get_init_state()
    state.messages.append(
        MESSAGES.AssistantMessage(role="assistant", content="", tool_calls=[_write("f")])
    )
    answer, _ = agent.generate_next_message(_result("f", "Error: not found", error=True), state)
    assert answer.content == NOT_YET  # a failed call backs nothing


def test_a_store_tool_is_known_as_a_change_by_its_type(monkeypatch: pytest.MonkeyPatch) -> None:
    toolkit: Any = importlib.import_module("tau2.environment.toolkit")

    @toolkit.is_tool(toolkit.ToolType.WRITE)
    def cancel_order(order_id: str) -> str:
        """Cancel an order.

        Args:
            order_id: The order id.
        """
        return order_id

    model = Model(["The order has been cancelled."])
    agent = _tool_agent(monkeypatch, model, "test_write_type", cancel_order)
    state = agent.get_init_state()
    state.messages.append(
        MESSAGES.AssistantMessage(
            role="assistant", content="", tool_calls=[_call("cancel_order", "k", order_id="1")]
        )
    )
    answer, _ = agent.generate_next_message(_result("k", "{}"), state)
    assert answer.content == "The order has been cancelled."  # backed by the store's answer
    model.answers = ["The order has been cancelled.", "Shall I cancel it?"]
    answer, _ = agent.generate_next_message(_user("cancel it"), agent.get_init_state())
    assert answer.content == "Shall I cancel it?"  # no store answer backs the first reply
    model.answers = ["Anything else I can help you with?"]
    answer, _ = agent.generate_next_message(_user("no thanks"), agent.get_init_state())
    assert answer.content == "Anything else I can help you with?"  # no skills: nothing open


def test_a_plain_yes_that_gets_only_talk_is_pointed_out_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = Judge(verdict=True)
    model = Model(["Great, thanks!", [_write()]])
    events: list[SkillEvent] = []
    agent = _agent(
        monkeypatch, model, "test_agreed", guide=None, enforce=_enforced(judge), events=events
    )
    state = agent.get_init_state()
    state.messages += [
        _user("cancel #W1"),
        MESSAGES.AssistantMessage(role="assistant", content="Shall I cancel #W1? (yes/no)"),
    ]
    answer, state = agent.generate_next_message(_user("Yes, please proceed."), state)
    assert [c.name for c in answer.tool_calls] == ["_lookup"]
    assert model.calls[1]["messages"][-1].content == NOTE + AGREED
    assert [e.event for e in events] == ["agreed", "confirmed"]

    model.answers = ["Sure.", "Sure."]  # reminded once per turn only
    state.messages.append(
        MESSAGES.AssistantMessage(role="assistant", content="Shall I cancel #W2 as well? (yes/no)")
    )
    answer, _ = agent.generate_next_message(_user("Yes."), state)
    assert answer.content == "Sure."
    assert model.answers == []


def test_a_last_answer_that_would_be_turned_back_becomes_a_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guess = [[_call("_find", str(i), email="x@y.com")] for i in range(MAX_INTERNAL + 1)]
    agent = _tool_agent(monkeypatch, Model(guess), "test_last_refused", _find)
    answer, _ = agent.generate_next_message(_user("help"), agent.get_init_state())
    assert answer.content == SAFE_REPLY


def test_closing_with_an_opened_request_still_open_is_pointed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toolkit: Any = importlib.import_module("tau2.environment.toolkit")
    as_tool: Any = importlib.import_module("tau2.environment.tool").as_tool

    @toolkit.is_tool(toolkit.ToolType.WRITE)
    def refund_api(order_id: str) -> str:
        """Refund an order.

        Args:
            order_id: The order id.
        """
        return order_id

    closing = "Is there anything else I can help you with?"
    model = Model([[_call("skill_request_refund")], closing, "Shall I refund order 7 now?"])
    monkeypatch.setattr(LLM_AGENT, "generate", model)
    events: list[SkillEvent] = []
    register(_guide, name="test_pending", events=events)
    agent = REGISTRY.get_agent_factory("test_pending")(
        tools=[as_tool(refund_api)], domain_policy="P", llm="openai/m", llm_args={}
    )
    answer, state = agent.generate_next_message(_user("refund order 7"), agent.get_init_state())
    assert answer.content == "Shall I refund order 7 now?"
    assert model.calls[2]["messages"][-1].content == NOTE + PENDING.format(
        items="`request_refund` (refund_api)"
    )
    assert [(e.event, e.skills[0]) for e in events if e.event != "ranked"] == [
        ("opened", "request_refund"),
        ("pending", "request_refund"),
    ]

    # once the refund went through, the conversation may close
    model.answers = [closing]
    state.messages.append(
        MESSAGES.AssistantMessage(
            role="assistant", content="", tool_calls=[_call("refund_api", "r", order_id="7")]
        )
    )
    answer, _ = agent.generate_next_message(_result("r", "{}"), state)
    assert answer.content == closing


def test_an_announced_lookup_must_be_made(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model(["Let me check your order now.", [_call("_lookup", "l", order_id="7")]])
    events: list[SkillEvent] = []
    agent = _agent(monkeypatch, model, "test_announced", guide=None, events=events)
    answer, _ = agent.generate_next_message(_user("where is order 7?"), agent.get_init_state())
    assert [c.name for c in answer.tool_calls] == ["_lookup"]
    assert model.calls[1]["messages"][-1].content == NOTE + ANNOUNCED
    assert [e.event for e in events] == ["announced"]


def test_a_turned_back_id_names_the_stores_lookup_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    toolkit: Any = importlib.import_module("tau2.environment.toolkit")

    @toolkit.is_tool(toolkit.ToolType.READ)
    def get_product(product_id: str) -> str:
        """Get a product.

        Args:
            product_id: The product id.
        """
        return product_id

    copied = [_call("_exchange", "x", order_id="#W1234567", item_ids=["1008292230"])]
    model = Model([copied, "Let me see."])
    agent = _tool_agent(monkeypatch, model, "test_lookups", _exchange, get_product)
    _, state = agent.generate_next_message(_user("swap it in #W1234567"), agent.get_init_state())
    notice = PLACEHOLDER.format(tool="_exchange", values="item_ids='1008292230'")
    assert state.messages[2].content == notice + " The store's lookup tools: get_product."


def test_the_same_skill_twice_in_one_answer_is_opened_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    twice = [_call("skill_request_refund", "a"), _call("skill_request_refund", "b")]
    agent = _agent(monkeypatch, Model([twice, "Which order?"]), "test_guided_twice")
    _, state = agent.generate_next_message(_user("refund"), agent.get_init_state())
    assert state.messages[2].content.startswith("Procedure `request_refund`")
    assert state.messages[3].content == REOPENED.format(skill="request_refund")
