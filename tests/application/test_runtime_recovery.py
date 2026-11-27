"""How the executor recovers inside a skill when a tool, or the model, gets something wrong."""

import json
import re
from collections.abc import Sequence
from typing import Any

from pydantic import JsonValue

from sslcs.adapters.runtime import InMemoryTools, ScriptedCustomer, ToolError
from sslcs.adapters.skill_yaml import loads_skill
from sslcs.application.runtime.actor import StepActor
from sslcs.application.runtime.executor import GraphExecutor
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from sslcs.domain.trace import BindingCleared, Outcome, ToolInvoked
from sslcs.ports.llm import (
    ChatOptions,
    ChatResponse,
    JsonSchema,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)

IDENTIFY = loads_skill("""
skill_id: identify_customer
name: Identify the customer
version: 1
provenance: {origin: manual, note: test skill}
scheduling:
  intent: identify_customer
  goal: Find the customer's user id.
  intent_examples: [I need help with my account]
  optional_entities:
    - {name: email, type: email, description: The customer's email}
    - {name: first_name, type: string, description: First name}
    - {name: last_name, type: string, description: Last name}
    - {name: zip, type: string, description: Zip code}
structure:
  entry_scene: S_IDENTIFY
  scenes:
    - scene_id: S_IDENTIFY
      type: ACQUIRE
      goal: Identify the customer.
      entry_step: extract_identity
      steps:
        - step_id: extract_identity
          act: EXTRACT
          instruction: Extract the email, or the first name, last name and zip code.
          outputs: [email, first_name, last_name, zip]
          next:
            - {when: exists($email), to: by_email}
            - {when: exists($first_name) and exists($last_name) and exists($zip), to: by_name}
            - {to: ask_identity}
        - step_id: ask_identity
          act: ASK_CUSTOMER
          instruction: Ask for the email, or the first name, last name and zip code.
          outputs: [email, first_name, last_name, zip]
          next: [{to: extract_identity}]
        - step_id: by_email
          act: LOOKUP
          tool: find_user_id_by_email
          instruction: Look up the user id by email.
          inputs: [email]
          outputs: [user_id]
          next:
            - {when: exists($user_id), to: YIELD_SUCCESS}
            - {to: ask_identity}
        - step_id: by_name
          act: LOOKUP
          tool: find_user_id_by_name_zip
          instruction: Look up the user id by name and zip code.
          inputs: [first_name, last_name, zip]
          outputs: [user_id]
          next:
            - {when: exists($user_id), to: YIELD_SUCCESS}
            - {to: ask_identity}
      on_success: S_DONE
      on_fail: END_FAIL
    - scene_id: S_DONE
      type: FINALIZE
      goal: Tell the customer they are identified.
      entry_step: done
      steps:
        - step_id: done
          act: RESPOND
          instruction: Tell the customer they have been identified.
          inputs: [user_id]
          next: [{to: YIELD_SUCCESS}]
      on_success: END_SUCCESS
policy: {risk_level: LOW}
""")

CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {
                "name": "find_user_id_by_email",
                "description": "Find a user by email",
                "kind": "read",
                "parameters": [{"name": "email", "type": "email", "description": "Email"}],
            },
            {
                "name": "find_user_id_by_name_zip",
                "description": "Find a user by name and zip code",
                "kind": "read",
                "parameters": [
                    {"name": "first_name", "type": "string", "description": "First name"},
                    {"name": "last_name", "type": "string", "description": "Last name"},
                    {"name": "zip", "type": "string", "description": "Zip code"},
                ],
            },
        ]
    }
)


class IdentityChat:
    """Extracts what the customer wrote - including an email the backend does not know."""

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
        usage = Usage(input_tokens=1, output_tokens=1, latency_s=0.0)
        customer = " ".join(re.findall(r"^Customer: (.*)$", prompt, flags=re.MULTILINE))
        if "Fill in each field" in prompt:
            email = re.search(r"[\w.]+@[\w.]+\w", customer)
            name = re.search(r"I'm (\w+) (\w+)", customer)
            zip_code = re.search(r"\b\d{5}\b", customer)
            answer = {
                "email": email.group(0) if email else None,
                "first_name": name.group(1) if name else None,
                "last_name": name.group(2) if name else None,
                "zip": zip_code.group(0) if zip_code else None,
            }
            return ChatResponse(model="script", content=json.dumps(answer), usage=usage)
        if "Write the single, polite question" in prompt:
            return ChatResponse(model="script", content="Name and zip code, please?", usage=usage)
        if "Call the tool" in prompt:  # no arguments: the executor fills them from the bindings
            call = ToolCall(call_id="c", name=tools[0].name, raw_arguments="{}", arguments={})
            return ChatResponse(model="script", content="", tool_calls=(call,), usage=usage)
        return ChatResponse(model="script", content="You are identified.", usage=usage)


def _tools() -> InMemoryTools:
    def by_email(args: dict[str, JsonValue]) -> JsonValue:
        raise ToolError("User not found")

    def by_name(args: dict[str, JsonValue]) -> JsonValue:
        return (
            "mei_kovacs_8020"
            if args == {"first_name": "Mei", "last_name": "Kovacs", "zip": "28236"}
            else None
        )

    return InMemoryTools({"find_user_id_by_email": by_email, "find_user_id_by_name_zip": by_name})


def test_a_value_the_lookup_rejected_is_not_used_again() -> None:
    """Regression: a wrong email was retried until the agent gave up, never the name and zip."""
    tools = _tools()
    chat: Any = IdentityChat()
    executor = GraphExecutor(StepActor(chat), tools, CATALOG)
    ticket = Ticket(
        ticket_id=TicketId("t"), text="my email is mei.k@gmail.com, I'm Mei Kovacs, 28236"
    )
    result = executor.run(IDENTIFY, ticket, ScriptedCustomer(["I already told you"]))
    assert result.outcome is Outcome.RESOLVED
    assert [name for name, _ in tools.calls] == [
        "find_user_id_by_email",
        "find_user_id_by_name_zip",
    ]
    assert result.state.bindings["user_id"] == "mei_kovacs_8020"
    assert "email" not in result.state.bindings
    (cleared,) = [e for e in result.state.trace if isinstance(e, BindingCleared)]
    assert cleared.name == "email"
    assert "User not found" in cleared.reason
    calls = [e for e in result.state.trace if isinstance(e, ToolInvoked)]
    assert calls[0].error == "User not found"
