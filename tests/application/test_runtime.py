"""The executor on the hand-written refund example, with a scripted model, tools and customer."""

import json
import re
import threading
from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import JsonValue

from sslcs.adapters.runtime import InMemoryTools, ScriptedCustomer, SingleMessageChannel, ToolError
from sslcs.application.routing import SkillRouter
from sslcs.application.runtime.actor import (
    StepActor,
    apply_example_format,
    restore_identifier,
    restore_identifiers,
    tool_spec,
)
from sslcs.application.runtime.agent import SupportAgent
from sslcs.application.runtime.executor import ExecutorConfig, GraphExecutor
from sslcs.application.runtime.policy import PolicyGuard
from sslcs.domain.ids import StepId, TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog, ToolDef
from sslcs.domain.trace import Outcome, PolicyFired, StepEntered, ToolInvoked
from sslcs.ports.llm import (
    ChatOptions,
    ChatResponse,
    JsonSchema,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)
from tests.fakes import FakeChat, KeywordEmbedder
from tests.helpers import example_data, example_skill, scene

CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {
                "name": "get_order",
                "description": "Fetch an order",
                "kind": "read",
                "parameters": [{"name": "order_id", "type": "identifier", "description": "Order"}],
            },
            {
                "name": "refund_api",
                "description": "Refund an order",
                "kind": "write",
                "irreversible": True,
                "parameters": [{"name": "order_id", "type": "identifier", "description": "Order"}],
            },
        ]
    }
)


class ScriptChat:
    """A small model whose behaviour is scripted from the prompt it receives."""

    def __init__(self, *, tool_args: dict[str, JsonValue] | None = None) -> None:
        self.tool_args: dict[str, JsonValue] | None = (
            {"order_id": "7"} if tool_args is None else tool_args
        )
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return "script"

    def chat(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] = (),
        response_schema: JsonSchema | None = None,
        options: ChatOptions | None = None,
    ) -> ChatResponse:
        prompt = messages[-1].content
        with self._lock:
            self.prompts.append(prompt)
        usage = Usage(input_tokens=10, output_tokens=2, latency_s=0.1)
        conversation = prompt.split("Conversation:\n", 1)[-1]
        customer = " ".join(re.findall(r"^Customer: (.*)$", conversation, flags=re.MULTILINE))
        if "Fill in each field" in prompt:
            found = re.search(r"order (\d+)", customer)
            answer = {"order_id": found.group(1) if found else None, "refund_reason": None}
            return ChatResponse(model="script", content=json.dumps(answer), usage=usage)
        if "Carry out the current step" in prompt:
            answer = {"eligibility_note": {"eligible": True, "days": 3}, "refund_reason": None}
            return ChatResponse(model="script", content=json.dumps(answer), usage=usage)
        if "Split the statement into its parts" in prompt:
            lines = re.findall(r"^Customer: (.*)$", conversation, flags=re.MULTILINE)
            statement = prompt.split("Statement: ", 1)[-1]
            quote = next((line for line in lines if "lawyer" in line.lower()), "")
            shown = "legal action" in statement and bool(quote)
            part = {"part": "legal threat", "shown": shown, "quote": quote if shown else ""}
            return ChatResponse(model="script", content=json.dumps({"parts": [part]}), usage=usage)
        if "Is the following statement true" in prompt:
            statement = prompt.rsplit("Statement: ", 1)[-1]
            if "legal action" in statement:
                holds = "lawyer" in customer.lower()
            elif "asked for a refund" in statement:
                holds = "refund" in customer.lower()
            else:  # the confirmation check
                holds = customer.lower().rstrip().endswith(("yes", "yes, go ahead"))
            return ChatResponse(model="script", content=json.dumps({"holds": holds}), usage=usage)
        if "explicitly confirm" in prompt:
            return ChatResponse(
                model="script", content="Shall I refund order 7? (yes/no)", usage=usage
            )
        if "Write the single, polite question" in prompt:
            return ChatResponse(model="script", content="Which order is it?", usage=usage)
        if "Call the tool" in prompt:
            name = re.search(r"Call the tool (\w+)", prompt)
            assert name is not None
            call = ToolCall(
                call_id="c1",
                name=name.group(1),
                raw_arguments=json.dumps(self.tool_args),
                arguments=self.tool_args,
            )
            return ChatResponse(model="script", content="", tool_calls=(call,), usage=usage)
        step = re.search(r"Current step \(RESPOND\): (.*)", prompt)
        return ChatResponse(
            model="script", content=f"[reply] {step.group(1) if step else ''}", usage=usage
        )


def make_order(**fields: Any) -> dict[str, JsonValue]:
    return {"status": "delivered", "days_since_delivery": 3, "total": 120, **fields}


def make_tools(
    order: dict[str, JsonValue] | None = None, *, refund_fails: bool = False
) -> InMemoryTools:
    def get_order(args: dict[str, JsonValue]) -> JsonValue:
        if args.get("order_id") != "7":
            raise ToolError("no such order")
        return order if order is not None else make_order()

    def refund(args: dict[str, JsonValue]) -> JsonValue:
        if refund_fails:
            raise ToolError("payment provider unavailable")
        return {"refund_id": "R-1"}

    return InMemoryTools({"get_order": get_order, "refund_api": refund})


def make_executor(
    tools: InMemoryTools, chat: ScriptChat | None = None, **config: Any
) -> GraphExecutor:
    actor = StepActor(chat or ScriptChat(), ChatOptions(reasoning_effort="none"))
    return GraphExecutor(actor, tools, CATALOG, ExecutorConfig(**config))


def make_ticket(text: str) -> Ticket:
    return Ticket(ticket_id=TicketId("t1"), text=text)


REFUND = example_skill("request_refund")


def _steps(result_state: Any) -> list[str]:
    return [e.position.step_id for e in result_state.trace if isinstance(e, StepEntered)]


def test_happy_path() -> None:
    tools = make_tools()
    customer = ScriptedCustomer(["yes, go ahead"])
    result = make_executor(tools).run(REFUND, make_ticket("please refund order 7"), customer)
    assert result.outcome is Outcome.RESOLVED
    assert [name for name, _ in tools.calls] == ["get_order", "refund_api"]
    assert tools.calls[0][1] == {"order_id": "7"}
    assert _steps(result.state) == [
        "extract_order",
        "lookup_order",
        "check_eligibility",
        "issue_refund",
        "confirm_refund",
    ]
    assert result.state.bindings["refund_id"] == {"refund_id": "R-1"}
    assert customer.questions == ["Shall I refund order 7? (yes/no)"]
    assert result.messages == (
        "Shall I refund order 7? (yes/no)",
        "[reply] Confirm the refund, quoting the refund id and the expected 5-7 business days.",
    )
    assert customer.sent == [result.messages[-1]]
    assert result.usage.input_tokens > 0
    assert result.reason == "completed S_CONFIRM"
    assert result.queue is None


def test_large_refund_is_escalated_before_any_money_moves() -> None:
    tools = make_tools(make_order(total=600))
    result = make_executor(tools).run(
        REFUND, make_ticket("refund order 7"), ScriptedCustomer(["yes"])
    )
    assert result.outcome is Outcome.ESCALATED
    assert result.queue == "finance"
    assert [name for name, _ in tools.calls] == ["get_order"]  # refund_api never called
    fired = [e for e in result.state.trace if isinstance(e, PolicyFired)]
    assert [e.rule_id for e in fired] == ["large_refund"]
    assert result.reason.startswith("policy large_refund")


def test_legal_threat_in_the_ticket_goes_straight_to_a_human() -> None:
    tools = make_tools()
    ticket = make_ticket("refund order 7 or my lawyer will hear about it")
    result = make_executor(tools).run(REFUND, ticket, ScriptedCustomer([]))
    assert result.outcome is Outcome.ESCALATED
    assert result.queue == "legal"
    assert tools.calls == []
    assert _steps(result.state) == ["extract_order"]  # the entry step was never executed


def test_missing_order_without_a_live_customer_waits() -> None:
    channel = SingleMessageChannel()
    result = make_executor(make_tools()).run(REFUND, make_ticket("I want my money back"), channel)
    assert result.outcome is Outcome.AWAITING_CUSTOMER
    assert channel.questions == ["Which order is it?"]
    assert result.messages == ("Which order is it?",)


def test_missing_order_asked_and_answered() -> None:
    tools = make_tools()
    customer = ScriptedCustomer(["it is order 7", "yes"])
    result = make_executor(tools).run(REFUND, make_ticket("I want my money back"), customer)
    assert result.outcome is Outcome.RESOLVED
    assert _steps(result.state)[:3] == ["extract_order", "ask_order", "extract_order"]
    assert result.state.bindings["order_id"] == "7"


def test_not_eligible_is_declined_politely() -> None:
    tools = make_tools(make_order(status="shipped"))
    result = make_executor(tools).run(REFUND, make_ticket("refund order 7"), ScriptedCustomer([]))
    assert result.outcome is Outcome.RESOLVED
    assert [name for name, _ in tools.calls] == ["get_order"]
    assert result.messages[-1].startswith("[reply] Politely explain")


def test_unknown_order_is_declined() -> None:
    tools = make_tools()
    executor = make_executor(tools, ScriptChat(tool_args={}))  # arguments come from the bindings
    result = executor.run(REFUND, make_ticket("refund order 9"), ScriptedCustomer([]))
    assert result.outcome is Outcome.RESOLVED
    (call,) = [e for e in result.state.trace if isinstance(e, ToolInvoked)]
    assert call.error == "no such order"
    assert "order" not in result.state.bindings


def test_failed_refund_goes_to_billing() -> None:
    tools = make_tools(refund_fails=True)
    result = make_executor(tools).run(
        REFUND, make_ticket("refund order 7"), ScriptedCustomer(["yes"])
    )
    assert result.outcome is Outcome.ESCALATED
    assert result.queue == "billing"
    assert _steps(result.state)[-1] == "escalate_refund_failure"


def test_customer_does_not_confirm() -> None:
    tools = make_tools()
    result = make_executor(tools).run(
        REFUND, make_ticket("refund order 7"), ScriptedCustomer(["no, wait"])
    )
    assert result.outcome is Outcome.FAILED
    assert "did not confirm refund_api" in result.reason
    assert [name for name, _ in tools.calls] == ["get_order"]


def test_confirmation_without_live_customer_waits() -> None:
    result = make_executor(make_tools()).run(
        REFUND, make_ticket("refund order 7"), SingleMessageChannel()
    )
    assert result.outcome is Outcome.AWAITING_CUSTOMER
    assert "confirmation needed for refund_api" in result.reason


def _skip_eligibility_check() -> Skill:
    data = example_data("request_refund")
    for scene_data in data["structure"]["scenes"]:
        for step in scene_data["steps"]:
            if step["step_id"] == "check_eligibility":
                step["next"] = [{"to": "YIELD_SUCCESS"}]
    return Skill.model_validate(data)


@pytest.mark.parametrize(
    ("order", "why"),
    [
        (make_order(status="shipped"), "does not hold"),
        ({"days_since_delivery": 3, "total": 10}, "could not be verified"),
    ],
)
def test_invariant_blocks_the_tool(order: dict[str, JsonValue], why: str) -> None:
    tools = make_tools(order)
    result = make_executor(tools).run(
        _skip_eligibility_check(), make_ticket("refund order 7"), ScriptedCustomer(["yes"])
    )
    assert result.outcome is Outcome.ESCALATED
    assert result.queue == "billing"
    assert why in result.reason
    assert [name for name, _ in tools.calls] == ["get_order"]


def test_tool_arguments_fall_back_to_bindings() -> None:
    tools = make_tools()
    executor = make_executor(tools, ScriptChat(tool_args={}))
    result = executor.run(REFUND, make_ticket("refund order 7"), ScriptedCustomer(["yes"]))
    assert result.outcome is Outcome.RESOLVED
    assert tools.calls[0][1] == {"order_id": "7"}


def test_tool_missing_from_catalog_fails() -> None:
    actor = StepActor(ScriptChat())
    executor = GraphExecutor(actor, make_tools(), ToolCatalog())
    result = executor.run(REFUND, make_ticket("refund order 7"), ScriptedCustomer([]))
    assert result.outcome is Outcome.FAILED
    assert "not in the catalog" in result.reason


def test_no_applicable_transition_fails() -> None:
    data = example_data("request_refund")
    step = data["structure"]["scenes"][0]["steps"][0]
    step["next"] = [
        {"when": "exists($order_id)", "to": "lookup_order"},
        {"when": '$order_id == "x"', "to": "ask_order"},
    ]
    result = make_executor(make_tools()).run(
        Skill.model_validate(data), make_ticket("no number here"), ScriptedCustomer([])
    )
    assert result.outcome is Outcome.FAILED
    assert result.reason == "no transition of step extract_order applies"


def test_repeated_asking_without_progress_fails() -> None:
    customer = ScriptedCustomer(["dunno", "not sure", "hmm", "?"])
    result = make_executor(make_tools(), max_step_visits=2).run(
        REFUND, make_ticket("refund please"), customer
    )
    assert result.outcome is Outcome.FAILED
    assert "repeated without progress" in result.reason


def test_step_budget() -> None:
    customer = ScriptedCustomer(["dunno"] * 10)
    result = make_executor(make_tools(), max_steps=2, max_step_visits=10).run(
        REFUND, make_ticket("refund please"), customer
    )
    assert result.outcome is Outcome.FAILED
    assert result.reason == "step budget of 2 exhausted"


def test_scene_failure_ends_the_skill() -> None:
    data = example_data("request_refund")
    data["structure"]["scenes"][0]["on_fail"] = "END_FAIL"
    executor = make_executor(make_tools(), ScriptChat(tool_args={}))
    result = executor.run(
        Skill.model_validate(data), make_ticket("refund order 9"), ScriptedCustomer([])
    )
    assert result.outcome is Outcome.FAILED
    assert result.reason == "scene S_ACQUIRE ended unsuccessfully"


def test_write_tool_without_confirmation_runs_directly() -> None:
    data = example_data("request_refund")
    data["policy"]["side_effects"][0]["requires_confirmation"] = False
    tools = make_tools()
    channel = SingleMessageChannel()  # no live customer needed any more
    result = make_executor(tools).run(
        Skill.model_validate(data), make_ticket("refund order 7"), channel
    )
    assert result.outcome is Outcome.RESOLVED
    assert [name for name, _ in tools.calls] == ["get_order", "refund_api"]
    assert channel.questions == []
    assert channel.sent == [result.messages[-1]]


class _Silent(ScriptChat):
    """Returns an empty text for replies (a model that produced nothing)."""

    def chat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse:
        response = super().chat(messages, **kwargs)
        return (
            response.model_copy(update={"content": ""})
            if "[reply]" in response.content
            else response
        )


def test_empty_reply_is_not_sent() -> None:
    channel = SingleMessageChannel()
    data = example_data("request_refund")
    data["policy"]["side_effects"][0]["requires_confirmation"] = False
    result = make_executor(make_tools(), _Silent()).run(
        Skill.model_validate(data), make_ticket("refund order 7"), channel
    )
    assert result.outcome is Outcome.RESOLVED
    assert channel.sent == []
    assert result.messages == ()


def test_policy_guard() -> None:
    guard = PolicyGuard(REFUND.policy, judge=lambda statement, bindings: True)
    decision = guard.escalation({"order": {"total": 900}}, include_nl=False)
    assert decision is not None
    assert (decision.rule_id, decision.queue) == ("large_refund", "finance")
    assert guard.escalation({"order": {"total": 10}}, include_nl=False) is None
    nl = guard.escalation({"order": {"total": 10}}, include_nl=True)
    assert nl is not None
    assert nl.rule_id == "legal_threat"
    assert guard.before_tool("get_order", {}) is None  # no invariant guards it
    assert guard.before_tool("refund_api", {"order": {"status": "delivered"}}) is None
    blocked = guard.before_tool("refund_api", {})
    assert blocked is not None
    assert "could not be verified" in blocked.reason
    assert (
        guard.confirmation_needed("refund_api")
        == "Moves money back to the customer's payment method."
    )
    assert guard.confirmation_needed("get_order") is None


class _Fixed:
    def __init__(self, content: str) -> None:
        self.content = content

    @property
    def model_name(self) -> str:
        return "fixed"

    def chat(self, messages: Sequence[Message], **kwargs: Any) -> ChatResponse:
        return ChatResponse(model="fixed", content=self.content)


def _actor(content: str) -> StepActor:
    chat: Any = _Fixed(content)
    return StepActor(chat)


def test_actor_extract_keeps_only_declared_non_empty_values() -> None:
    _, step = REFUND.step(StepId("extract_order"))
    raw = json.dumps({"order_id": "7", "refund_reason": "", "extra": 1})
    assert _actor(raw).extract(REFUND, step, [Message.user("x")], {}) == {"order_id": "7"}
    assert _actor("not json").extract(REFUND, step, [Message.user("x")], {}) == {}
    assert _actor("[1]").extract(REFUND, step, [Message.user("x")], {}) == {}


def test_actor_judge_parsing() -> None:
    assert _actor('{"holds": true}').judge("s", []) is True
    assert _actor('{"holds": "maybe"}').judge("s", []) is None
    assert _actor("nope").judge("s", []) is None


def test_actor_judge_sees_the_known_data_but_not_the_raw_ticket() -> None:
    """Only a tool result settles which payment method was chosen, so the judge must see it."""
    chat = FakeChat([ChatResponse(model="f", content='{"holds": true}')])
    bindings = {"ticket": "raw ticket", "payment_method_id": "credit_card_9513926"}
    statement = "if the chosen payment method is a gift card, it has enough balance"
    assert StepActor(chat).judge(statement, [Message.user("yes")], bindings) is True
    prompt = chat.calls[0].messages[-1].content
    assert "credit_card_9513926" in prompt
    assert "raw ticket" not in prompt
    assert "'if X, then Y' is true when X does not apply" in prompt
    assert prompt.endswith(f"Statement: {statement!r}")


def test_actor_request_reading() -> None:
    two = '{"requests": ["how many t-shirt options exist", "return the headphones", 3]}'
    assert _actor(two).requests("m", []) == [
        "how many t-shirt options exist",
        "return the headphones",
    ]
    assert _actor('{"requests": []}').requests("thanks!", []) == []
    assert _actor('{"requests": "x"}').requests("m", []) is None
    assert _actor("nope").requests("m", []) is None
    chat = FakeChat([ChatResponse(model="f", content='{"requests": []}')])
    StepActor(chat).requests("thanks", [Message.assistant("Done.")])
    prompt = chat.calls[0].messages[-1].content
    assert "Agent: Done." in prompt
    assert "Latest customer message: 'thanks'" in prompt


def test_tool_spec() -> None:
    spec = tool_spec(CATALOG.tools[0])
    assert spec.name == "get_order"
    assert spec.parameters == {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "Order"}},
        "required": ["order_id"],
    }


def test_agent_routes_then_executes() -> None:
    library = SkillLibrary(skills=(REFUND, example_skill("authenticate_customer")))
    embedder = KeywordEmbedder(["refund", "money", "email", "account", "login"])
    router = SkillRouter(library.active(), embedder)
    agent = SupportAgent(library, router, make_executor(make_tools()), route_threshold=0.5)
    handled = agent.handle(make_ticket("refund order 7 money back"), ScriptedCustomer(["yes"]))
    assert handled.routed
    assert handled.route.top is not None
    assert handled.route.top.unit_id == "request_refund"
    assert handled.outcome is Outcome.RESOLVED
    unrouted = agent.handle(make_ticket("zzz"), SingleMessageChannel())
    assert not unrouted.routed
    assert unrouted.outcome is Outcome.ESCALATED
    assert unrouted.queue == "support"
    assert unrouted.execution is None
    both = agent.handle_all([make_ticket("zzz")], [SingleMessageChannel()])
    assert len(both) == 1


def test_agent_rejects_a_router_over_other_skills() -> None:
    library = SkillLibrary(skills=(REFUND,))
    embedder = KeywordEmbedder(["refund"])
    router = SkillRouter([REFUND, example_skill("authenticate_customer")], embedder)
    with pytest.raises(ValueError, match=r"not active skills.*authenticate_customer"):
        SupportAgent(library, router, make_executor(make_tools()), route_threshold=0.5)


def test_in_memory_tools() -> None:
    tools = make_tools()
    assert tools.call("nope", {}).error == "unknown tool 'nope'"
    assert tools.call("get_order", {"order_id": "1"}).error == "no such order"
    assert tools.call("get_order", {"order_id": "7"}).ok


def test_scripted_customer_runs_out_of_replies() -> None:
    customer = ScriptedCustomer(["a"])
    assert customer.ask("q1") == "a"
    assert customer.ask("q2") is None
    customer.send("hello")
    assert customer.sent == ["hello"]


def test_tool_spec_with_a_list_parameter() -> None:
    tool = ToolCatalog.model_validate(
        {
            "tools": [
                {
                    "name": "return_items",
                    "description": "Return items",
                    "kind": "write",
                    "parameters": [
                        {"name": "order_id", "type": "string", "description": "Order"},
                        {
                            "name": "item_ids",
                            "type": "string",
                            "description": "Items",
                            "is_list": True,
                        },
                    ],
                }
            ]
        }
    ).tools[0]
    assert tool_spec(tool).parameters["properties"] == {
        "order_id": {"type": "string", "description": "Order"},
        "item_ids": {"type": "array", "items": {"type": "string"}, "description": "Items"},
    }


def test_a_decide_step_with_outputs_works_them_out() -> None:
    data = example_data("request_refund")
    scene(data, "S_VERIFY")["steps"][0]["outputs"] = ["eligibility_note", "refund_reason"]
    chat = ScriptChat()
    tools = make_tools()
    result = make_executor(tools, chat).run(
        Skill.model_validate(data), make_ticket("please refund order 7"), ScriptedCustomer(["yes"])
    )
    assert result.state.bindings["eligibility_note"] == {"eligible": True, "days": 3}
    assert "refund_reason" not in result.state.bindings  # null: not determined
    decide = [p for p in chat.prompts if "Carry out the current step" in p]
    assert len(decide) == 1
    assert "Current step (DECIDE): Decide whether the order is eligible" in decide[0]
    assert '"order"' in decide[0]  # the known data (tool results) is shown


def test_a_decide_step_without_outputs_asks_no_model() -> None:
    chat = ScriptChat()
    make_executor(make_tools(), chat).run(
        REFUND, make_ticket("please refund order 7"), ScriptedCustomer(["yes"])
    )
    assert not any("Carry out the current step" in p for p in chat.prompts)


def test_decide_schema_types_entities_and_leaves_other_outputs_free() -> None:
    data = example_data("request_refund")
    step_data = scene(data, "S_VERIFY")["steps"][0]
    step_data["outputs"] = ["order_id", "eligibility_note"]
    skill = Skill.model_validate(data)
    _, step = skill.step(StepId("check_eligibility"))
    chat = FakeChat([ChatResponse(model="fake", content=json.dumps({"order_id": "7"}))])
    values = StepActor(chat, ChatOptions()).decide(skill, step, [Message.user("hi")], {})
    assert values == {"order_id": "7"}
    schema = chat.calls[0].response_schema
    assert schema is not None
    properties: Any = schema["properties"]
    assert properties["order_id"]["type"] == ["string", "null"]
    assert "type" not in properties["eligibility_note"]


def test_natural_language_invariants_use_the_plain_judge() -> None:
    data = example_data("request_refund")
    data["policy"]["invariants"].append(
        {
            "rule_id": "customer_asked",
            "description": "The customer asked for the refund themselves",
            "must_hold": 'nl("the customer asked for a refund")',
            "guards": ["refund_api"],
            "queue": "billing",
        }
    )
    chat = ScriptChat()
    result = make_executor(make_tools(), chat).run(
        Skill.model_validate(data), make_ticket("please refund order 7"), ScriptedCustomer(["yes"])
    )
    assert result.outcome is Outcome.RESOLVED
    plain = [p for p in chat.prompts if "Is the following statement true" in p]
    assert any("the customer asked for a refund" in p for p in plain)


def _identify_skill() -> Skill:
    """Collect first name and zip (possibly over several turns), then reply."""
    return Skill.model_validate(
        {
            "skill_id": "identify",
            "name": "Identify",
            "version": 1,
            "provenance": {"origin": "manual"},
            "scheduling": {
                "intent": "identify",
                "goal": "Identify the customer.",
                "intent_examples": ["who am i"],
                "optional_entities": [
                    {"name": "first_name", "type": "string", "description": "First name"},
                    {"name": "zip", "type": "string", "description": "Zip code"},
                ],
            },
            "structure": {
                "entry_scene": "S",
                "scenes": [
                    {
                        "scene_id": "S",
                        "type": "ACQUIRE",
                        "goal": "Collect the details.",
                        "entry_step": "collect",
                        "steps": [
                            {
                                "step_id": "collect",
                                "act": "EXTRACT",
                                "instruction": "Find first name and zip.",
                                "inputs": ["ticket"],
                                "outputs": ["first_name", "zip"],
                                "next": [
                                    {"when": "exists($first_name) and exists($zip)", "to": "done"},
                                    {"to": "ask"},
                                ],
                            },
                            {
                                "step_id": "ask",
                                "act": "ASK_CUSTOMER",
                                "instruction": "Ask for the missing details.",
                                "outputs": ["first_name", "zip"],
                                "next": [{"to": "collect"}],
                            },
                            {
                                "step_id": "done",
                                "act": "RESPOND",
                                "instruction": "Thank the customer.",
                                "inputs": ["first_name", "zip"],
                                "next": [{"to": "YIELD_SUCCESS"}],
                            },
                        ],
                        "on_success": "END_SUCCESS",
                    }
                ],
            },
            "policy": {"risk_level": "LOW"},
        }
    )


def _reply(content: str) -> ChatResponse:
    return ChatResponse(model="fake", content=content)


def test_visits_that_bring_new_information_do_not_count() -> None:
    nothing = json.dumps({"first_name": None, "zip": None})
    name = json.dumps({"first_name": "Mia", "zip": None})
    both = json.dumps({"first_name": "Mia", "zip": "29203"})
    chat = FakeChat(
        [
            _reply(nothing),  # collect (visit 1)
            _reply("Your name and zip?"),  # ask
            _reply(name),  # extract after the answer "Mia"
            _reply(name),  # collect (visit 2: new information since visit 1)
            _reply("And your zip?"),  # ask
            _reply(both),  # extract after "29203"
            _reply(both),  # collect (visit 3: new information again)
            _reply("Thank you, Mia."),  # done
        ]
    )
    executor = GraphExecutor(
        StepActor(chat, ChatOptions()), make_tools(), CATALOG, ExecutorConfig(max_step_visits=1)
    )
    result = executor.run(
        _identify_skill(), make_ticket("hello"), ScriptedCustomer(["Mia", "29203"])
    )
    assert result.outcome is Outcome.RESOLVED
    assert result.state.bindings["zip"] == "29203"


def test_identifiers_keep_the_customers_exact_spelling() -> None:
    conversation = [
        Message.assistant("Which order? For example #W0000001."),
        Message.user("It's order #W2378156. Items 1151293680 and #A9."),
    ]
    assert restore_identifier("W2378156", conversation) == "#W2378156"
    assert restore_identifier("#W2378156", conversation) == "#W2378156"
    assert restore_identifier("1151293680", conversation) == "1151293680"
    assert restore_identifier("W0000001", conversation) == "W0000001"  # only the agent wrote it
    assert restore_identifier("W9999999", conversation) == "W9999999"  # never invented
    assert restore_identifier("order W2378156", conversation) == "order W2378156"  # not an id
    assert restore_identifiers(
        {"order_id": "W2378156", "item_ids": ["A9", "1151293680"], "count": 2}, conversation
    ) == {"order_id": "#W2378156", "item_ids": ["#A9", "1151293680"], "count": 2}


def test_tool_arguments_restore_identifiers() -> None:
    arguments: dict[str, JsonValue] = {"order_id": "7"}
    chat = ScriptChat(tool_args=arguments)
    actor = StepActor(chat, ChatOptions())
    _, step = REFUND.step(StepId("lookup_order"))
    tool = CATALOG.tools[0]
    conversation = [Message.user("refund order #7 please")]
    assert actor.tool_arguments(REFUND, step, tool, conversation, {}) == {"order_id": "#7"}


def test_a_reply_may_report_only_the_changes_actually_made() -> None:
    """Regression: a reply claimed a cancellation on a path where no tool had run."""
    chat = ScriptChat()
    tools = make_tools()
    make_executor(tools, chat).run(
        REFUND, make_ticket("please refund order 7"), ScriptedCustomer(["yes"])
    )
    (confirm,) = [p for p in chat.prompts if "Current step (RESPOND): Confirm" in p]
    assert 'refund_api({"order_id": "7"}) succeeded' in confirm
    assert "get_order" not in confirm.split("Changes actually made")[1]  # reads are not changes

    chat = ScriptChat()
    make_executor(make_tools(make_order(status="shipped")), chat).run(
        REFUND, make_ticket("refund order 7"), ScriptedCustomer([])
    )
    (decline,) = [p for p in chat.prompts if "Current step (RESPOND): Politely" in p]
    assert "Changes actually made for the customer so far:\n- none" in decline
    assert "unless it is listed above" in decline


def test_untyped_outputs_take_the_type_the_conditions_give_them() -> None:
    """Regression: ``$go_ahead == true`` never held because the extractor wrote the text "yes"."""
    data = example_data("request_refund")
    acquire = scene(data, "S_ACQUIRE")
    acquire["steps"][0]["outputs"] = ["order_id", "go_ahead", "choice", "count"]
    acquire["steps"][0]["next"] = [
        {"when": '$go_ahead == true and $choice in ["refund", "credit"]', "to": "lookup_order"},
        {"when": '$count == 2 or $choice != "none"', "to": "lookup_order"},
        {"to": "ask_order"},
    ]
    skill = Skill.model_validate(data)
    _, step = skill.step(StepId("extract_order"))
    chat = FakeChat([ChatResponse(model="f", content=json.dumps({"go_ahead": True}))])
    assert StepActor(chat).extract(skill, step, [Message.user("yes")], {}) == {"go_ahead": True}
    schema = chat.calls[0].response_schema
    assert schema is not None
    properties: Any = schema["properties"]
    assert properties["order_id"]["type"] == ["string", "null"]  # a declared entity keeps its type
    assert properties["go_ahead"]["type"] == ["boolean", "null"]
    assert properties["choice"]["enum"] == ["refund", "credit", "none", None]
    assert properties["count"]["type"] == ["string", "null"]  # numbers: no constraint implied


def test_an_identifier_is_spelled_as_the_known_data_spells_it() -> None:
    """The customer writes "W2378156", but only the profile's "#W2378156" finds the order."""
    conversation = [Message.user("my order is W2378156")]
    known: dict[str, JsonValue] = {
        "ticket": "#W2378156 in the raw ticket does not count",
        "user": {"orders": ["#W2378156", "#W6247578"], "payment_methods": {"#gift_1": {}}},
    }
    assert restore_identifier("W2378156", conversation, known) == "#W2378156"
    assert restore_identifier("gift_1", conversation, known) == "#gift_1"  # keys count too
    assert restore_identifier("W1111111", conversation, known) == "W1111111"  # never invented
    assert restore_identifier("W2378156", conversation, {"ticket": "#W2378156"}) == "W2378156"
    chat = FakeChat([ChatResponse(model="f", content=json.dumps({"order_id": "W2378156"}))])
    _, step = REFUND.step(StepId("extract_order"))
    assert StepActor(chat).extract(REFUND, step, conversation, known) == {"order_id": "#W2378156"}


def test_a_reply_is_told_which_tool_calls_failed() -> None:
    """Regression: right after "Order not found" a reply said the exchange was requested."""
    chat = ScriptChat(tool_args={"order_id": "9"})
    make_executor(make_tools(), chat).run(
        REFUND, make_ticket("refund order 9"), ScriptedCustomer([])
    )
    (decline,) = [p for p in chat.prompts if "Current step (RESPOND): Politely" in p]
    assert (
        'Tool calls that failed:\n- get_order({"order_id": "9"}) failed: no such order' in decline
    )
    assert "follow the one that matches what actually happened" in decline


def test_a_stray_quote_is_not_part_of_an_identifier() -> None:
    conversation = [Message.user("the lamp is item 8384507844")]
    assert restore_identifier('"8384507844', conversation) == "8384507844"
    assert restore_identifier("'#W1'", []) == "#W1"
    assert restore_identifier('"', []) == '"'  # nothing else left: unchanged


def test_documented_identifier_formats() -> None:
    """Customers often leave out the '#' that the documented example has."""
    order = "The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning."
    assert apply_example_format("W2378156", order) == "#W2378156"
    assert apply_example_format("#W2378156", order) == "#W2378156"
    assert apply_example_format("W23781", order) == "W23781"  # another shape: left alone
    assert apply_example_format("2378156", order) == "2378156"
    assert apply_example_format("1008292230", "The item id, such as '1008292230'.") == "1008292230"
    assert apply_example_format("W2378156", "The order id.") == "W2378156"  # no example given


def test_tool_arguments_use_the_documented_format() -> None:
    tool = ToolDef.model_validate(
        {
            "name": "get_order_details",
            "description": "Get an order",
            "kind": "read",
            "parameters": [
                {"name": "order_id", "type": "identifier", "description": "such as '#W0000000'"},
                {
                    "name": "item_ids",
                    "type": "identifier",
                    "is_list": True,
                    "description": "Items, each such as '#I000'",
                },
            ],
        }
    )
    call = ToolCall(
        call_id="c",
        name=tool.name,
        raw_arguments="{}",
        arguments={"order_id": "W2378156", "item_ids": ["I123", 7]},
    )
    chat = FakeChat([ChatResponse(model="f", content="", tool_calls=(call,))])
    _, step = REFUND.step(StepId("lookup_order"))
    arguments = StepActor(chat).tool_arguments(REFUND, step, tool, [Message.user("hi")], {})
    assert arguments == {"order_id": "#W2378156", "item_ids": ["#I123", 7]}
