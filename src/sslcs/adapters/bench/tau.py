"""τ³-bench (tau2-bench v1.0.1) as a source of tools, policy and tickets.

* ``tool_catalog``: the benchmark's real tools as a ``ToolCatalog``, so induced skills call the
  actual backend API.
* ``pseudo_ticket``: one ticket per task. Telecom tasks carry a ``ticket`` field; retail and
  airline tasks use the customer's ``reason_for_call``. Fields that only steer the simulated
  customer (``known_info``, ``unknown_info``, ``task_instructions``) are not used.

Irreversibility is not marked by the benchmark; it is set per domain from its written policy
(quoted below). The hand-over tool is left out of the catalog: skills express a hand-over as an
ESCALATE step, which the benchmark agent turns into that tool call.
"""

import importlib
from collections.abc import Mapping, Sequence
from typing import Any, Final

from pydantic import JsonValue

from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId, VarName
from sslcs.domain.layers import EntityType
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog, ToolDef, ToolKind, ToolParam

HANDOFF_TOOL: Final = "transfer_to_human_agents"

IRREVERSIBLE: Final[Mapping[str, frozenset[str]]] = {
    "retail": frozenset(
        {
            # "the order status will be changed to 'cancelled', and the total will be refunded"
            "cancel_pending_order",
            # "This action can only be called once ... The agent will not be able to modify or
            # cancel the order anymore."
            "modify_pending_order_items",
            # "Exchange or modify order tools can only be called once per order."
            "exchange_delivered_order_items",
            # refund to the original payment method or a gift card
            "return_delivered_order_items",
            # "The original payment method will be refunded"
            "modify_pending_order_payment",
        }
    ),
}
"""Write tools whose effect cannot be undone, per domain (address changes can simply be redone)."""

_SCALARS: Final = {
    "string": EntityType.STRING,
    "integer": EntityType.INTEGER,
    "number": EntityType.NUMBER,
    "boolean": EntityType.BOOLEAN,
}
_READ_LIKE: Final = {"read", "think", "generic"}
"""Benchmark tool types without side effects (``calculate`` is generic)."""


class TauTaskTicket(Frozen):
    task_id: str
    ticket: Ticket


def _parameter(name: str, schema: Mapping[str, Any], required: bool) -> ToolParam:
    kind: Any = schema.get("type")
    is_list = kind == "array"
    if is_list:
        items: Mapping[str, Any] = schema.get("items") or {}
        kind = items.get("type")
    if kind not in _SCALARS:
        raise ValueError(f"parameter {name!r}: unsupported JSON type {schema!r}")
    return ToolParam(
        name=VarName(name),
        type=_SCALARS[kind],
        description=str(schema.get("description") or name.replace("_", " ")),
        required=required,
        is_list=is_list,
    )


def tool_def(schema: Mapping[str, Any], tool_type: str, irreversible: bool) -> ToolDef:
    """One OpenAI-style function schema (``{"type": "function", "function": {...}}``)."""
    function: Mapping[str, Any] = schema["function"]
    parameters: Mapping[str, Any] = function.get("parameters") or {}
    required: set[str] = set(parameters.get("required") or [])
    properties: Mapping[str, Mapping[str, Any]] = parameters.get("properties") or {}
    if tool_type not in _READ_LIKE | {"write"}:
        raise ValueError(f"tool {function['name']!r}: unknown tool type {tool_type!r}")
    description = str(function.get("description") or function["name"]).strip().split("\n")[0]
    return ToolDef(
        name=function["name"],
        description=description,
        kind=ToolKind.WRITE if tool_type == "write" else ToolKind.READ,
        irreversible=irreversible,
        parameters=tuple(
            _parameter(name, spec, name in required) for name, spec in properties.items()
        ),
    )


def tool_catalog(
    schemas: Sequence[Mapping[str, Any]],
    tool_types: Mapping[str, str],
    irreversible: frozenset[str],
    *,
    exclude: frozenset[str] = frozenset({HANDOFF_TOOL}),
) -> ToolCatalog:
    """The benchmark's tools as a catalog (``tool_types``: name -> read / write / generic ...)."""
    names = {s["function"]["name"] for s in schemas}
    unknown = irreversible - names
    if unknown:
        raise ValueError(f"irreversible tools not in the benchmark: {sorted(unknown)}")
    return ToolCatalog(
        tools=tuple(
            tool_def(s, tool_types[s["function"]["name"]], s["function"]["name"] in irreversible)
            for s in schemas
            if s["function"]["name"] not in exclude
        )
    )


def pseudo_ticket(domain: str, task: Mapping[str, JsonValue]) -> TauTaskTicket:
    """The ticket text of one benchmark task (see the module docstring for what is used)."""
    task_id = str(task["id"])
    text = task.get("ticket")
    if not isinstance(text, str) or not text.strip():
        scenario = task.get("user_scenario")
        instructions = scenario.get("instructions") if isinstance(scenario, dict) else None
        reason = instructions.get("reason_for_call") if isinstance(instructions, dict) else None
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"task {task_id}: no ticket text (ticket / reason_for_call)")
        text = reason
    ticket = Ticket(ticket_id=TicketId(f"tau-{domain}-{task_id}"), text=text.strip())
    return TauTaskTicket(task_id=task_id, ticket=ticket)


class TauGoldTask(Frozen):
    """A task with what checking a library against it needs (evaluation only)."""

    task_id: str
    ticket: Ticket
    actions: tuple[str, ...]
    """Names of the tool calls a correct agent makes, in order (the task's gold actions)."""


def gold_task(domain: str, task: Mapping[str, JsonValue]) -> TauGoldTask:
    criteria = task.get("evaluation_criteria")
    actions = criteria.get("actions") if isinstance(criteria, dict) else None
    names = (
        tuple(str(a["name"]) for a in actions if isinstance(a, dict) and "name" in a)
        if isinstance(actions, list)
        else ()
    )
    pseudo = pseudo_ticket(domain, task)
    return TauGoldTask(task_id=pseudo.task_id, ticket=pseudo.ticket, actions=names)


class TauDomain(Frozen):
    """What induction needs from one benchmark domain."""

    name: str
    catalog: ToolCatalog
    policy: str
    train: tuple[TauTaskTicket, ...]
    test_ids: tuple[str, ...]


def load_domain(name: str) -> TauDomain:
    """Read tools, policy, splits and train tickets from the installed benchmark."""
    # tau2 ships without type information
    tool_type_attr: str = importlib.import_module("tau2.environment.toolkit").TOOL_TYPE_ATTR
    registry: Any = importlib.import_module("tau2.registry").registry
    if name not in IRREVERSIBLE:
        raise ValueError(f"no irreversibility mapping for domain {name!r}")
    environment = registry.get_env_constructor(name)()
    tools = environment.get_tools()
    tool_types = {
        t.name: getattr(getattr(environment.tools, t.name), tool_type_attr).value for t in tools
    }
    tasks = {t.id: t.model_dump(mode="json") for t in registry.get_tasks_loader(name)("base")}
    splits = registry.get_task_splits_loader(name)()
    return TauDomain(
        name=name,
        catalog=tool_catalog([t.openai_schema for t in tools], tool_types, IRREVERSIBLE[name]),
        policy=environment.get_policy(),
        train=tuple(pseudo_ticket(name, tasks[i]) for i in splits["train"]),
        test_ids=tuple(splits["test"]),
    )


def gold_tasks(name: str, split: str) -> tuple[TauGoldTask, ...]:
    """The tasks of one official split with their tickets and gold actions.

    For evaluation only: induction reads the train tickets through ``load_domain`` and never sees
    a test task or any gold action."""
    registry: Any = importlib.import_module("tau2.registry").registry
    tasks = {t.id: t.model_dump(mode="json") for t in registry.get_tasks_loader(name)("base")}
    splits: dict[str, list[str]] = registry.get_task_splits_loader(name)()
    if split not in splits:
        raise ValueError(f"unknown split {split!r}; known: {', '.join(sorted(splits))}")
    return tuple(gold_task(name, tasks[i]) for i in splits[split])
