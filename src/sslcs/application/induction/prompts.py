"""Teacher prompts for induction.

The skill-authoring guide states every rule the validator enforces (``sslcs.domain.graph`` and the
tool catalog check), since unstated rules are the ones the teacher breaks.
"""

import json
from collections.abc import Sequence
from typing import Final

from pydantic import JsonValue

from sslcs.application.induction.models import TicketGroup
from sslcs.domain.condition_syntax import CONDITION_SYNTAX_HELP
from sslcs.domain.skill import Skill
from sslcs.domain.tools import ToolCatalog, tool_catalog_summary

TICKET_NOTE: Final = (
    "Tickets are raw customer messages of one company, possibly with typos. Personal data is "
    "anonymised as placeholders such as {{Order Number}}."
)

INVENTORY_SYSTEM: Final = f"""\
You are designing the skill library of a customer-support automation system. {TICKET_NOTE}

A *skill* is one reusable procedure an agent follows to resolve one kind of request. Group the \
tickets by the procedure needed to resolve them (what the agent must do), not by wording:
- tickets that need the same steps belong to the same skill, however differently they are phrased;
- tickets that need different steps (e.g. cancelling an order vs. changing it) belong to \
different skills, even if they mention the same object;
- do not create a skill for a single vague message if it could belong to another skill.

skill_id: snake_case verb_object naming the customer goal (e.g. cancel_order, track_refund); \
letters, digits and underscores only, starting with a letter; unique.
Refer to tickets by their number. Every ticket number may appear at most once in the whole \
answer. Put tickets that are too vague or off-topic to define or join a skill in 'unassigned'."""


def inventory_prompt(tickets: Sequence[str], existing: Sequence[tuple[str, str, str]] = ()) -> str:
    """``existing``: (skill_id, name, description) of skills already in the library."""
    lines = [f"{i}. {text}" for i, text in enumerate(tickets, start=1)]
    parts = [f"## Tickets ({len(tickets)})", *lines]
    if existing:
        parts += [
            "",
            "## Skills that already exist",
            *[f"- {sid}: {name}. {description}" for sid, name, description in existing],
            "",
            "These tickets were NOT matched to an existing skill by the router, but some may "
            "still belong to one: list those under 'existing' with the skill_id. Create new "
            "groups only for procedures no existing skill covers; never reuse an existing "
            "skill_id for a new group.",
        ]
    else:
        parts += ["", "The library is empty: 'existing' must be empty."]
    parts += ["", "Group the tickets into skills."]
    return "\n".join(parts)


SPLIT_SYSTEM: Final = f"""\
You prepare customer tickets for building a skill library of a customer-support automation \
system. {TICKET_NOTE}

A ticket may contain several separate requests (e.g. return one item AND cancel another order). \
A skill handles one kind of request, so list every separate request of every ticket:
- one request = one action the agent must carry out (cancel, return, exchange, modify, update an \
address, look something up, ...), possibly on several items at once: "exchange the bottle and \
the lamp" is ONE exchange request;
- a fallback is its own request: "remove the jacket, or cancel the order if that is not possible" \
is a removal request and a cancellation request (state the condition in its text);
- quote the customer's own words as closely as possible; keep identifiers (order ids, item \
names) as given;
- a ticket with a single request is listed once with its text copied verbatim.
Refer to tickets by their number; every ticket must appear at least once."""


def split_prompt(tickets: Sequence[str]) -> str:
    lines = [f"{i}. {text}" for i, text in enumerate(tickets, start=1)]
    return "\n".join(
        [f"## Tickets ({len(tickets)})", *lines, "", "List the separate requests of every ticket."]
    )


IMAGINE_SYSTEM: Final = """\
You prepare the skill library of a customer-support automation system for a company that has \
not collected any customer messages yet. You know only the company's written support policy and \
the tools its agents can use.

Write realistic messages that customers of this company will send:
- one request per message, written as the customer would write it, with varied wording and \
details (invented order numbers, item names, names and addresses where natural);
- together, the messages cover every kind of request the policy and the tools let an agent \
handle, including requests the policy forbids or that need a human agent;
- no two messages may be the same."""


def imagine_prompt(policy: str, catalog: ToolCatalog, n: int, seed: int = 0) -> str:
    """``seed`` > 0 asks for another, independent set (answers are cached by their prompt)."""
    ask = f"Write exactly {n} customer messages."
    if seed:
        ask += f" This is independent set number {seed + 1}: write it afresh."
    return "\n".join(
        [
            "## Company policy",
            policy.strip(),
            "",
            "## Tools the agents can use",
            tool_catalog_summary(catalog) or "(no tools)",
            "",
            ask,
        ]
    )


AUDIT_SYSTEM: Final = f"""\
You review one group of customer tickets before a single skill (procedure) is written for all of \
them. {TICKET_NOTE}

A ticket is a *misfit* if resolving it needs a different outcome than the skill's description \
promises, so the agent would have to follow different steps (e.g. the customer asks which \
delivery options exist, but the skill places an order; or the customer reports an error while \
signing up, but the skill resets a forgotten password). A ticket is NOT a misfit if it asks for \
the same thing in other words, or for a close variant the same steps resolve. If you are unsure, \
keep the ticket. Misfits are not lost: they are placed again afterwards."""


def audit_prompt(skill_id: str, name: str, description: str, tickets: Sequence[str]) -> str:
    lines = [f"{i}. {text}" for i, text in enumerate(tickets, start=1)]
    return "\n".join(
        [
            "## Skill",
            f"{skill_id}: {name}. {description}",
            "",
            f"## Tickets ({len(tickets)})",
            *lines,
            "",
            "List the misfits by ticket number (an empty list if every ticket fits).",
        ]
    )


REFINE_SYSTEM: Final = f"""\
You review one group of customer tickets before a single skill (procedure) is written for all of \
them. {TICKET_NOTE}

Decide whether one procedure really resolves every ticket in the group. Tickets about the same \
topic often need different resolutions: e.g. "how long does a transfer take?" needs general \
information, "my transfer is still pending" needs the agent to look up that transfer, and "the \
recipient never received my money" needs an investigation. Split the group into subgroups when, \
and only when, its tickets need different resolutions: different information to give, different \
checks or look-ups, or different actions. Keep together tickets that the same steps resolve, \
however differently they are worded, and close variants of one request. If one procedure fits \
all tickets, return a single subgroup with all of them.

Every ticket number must appear in exactly one subgroup. skill_id of a subgroup: snake_case \
verb_object naming the customer goal, unique, and different from the skills listed as taken (one \
subgroup may keep the group's own skill_id)."""


def refine_prompt(
    skill_id: str, name: str, description: str, tickets: Sequence[str], taken: Sequence[str]
) -> str:
    lines = [f"{i}. {text}" for i, text in enumerate(tickets, start=1)]
    return "\n".join(
        [
            "## Group",
            f"{skill_id}: {name}. {description}",
            "",
            f"## Tickets ({len(tickets)})",
            *lines,
            "",
            "## skill_ids already taken by other groups and skills",
            ", ".join(sorted(taken)) or "none",
            "",
            "Return the subgroups (a single one if the group needs only one procedure).",
        ]
    )


LEFTOVER_SYSTEM: Final = f"""\
You are completing the skill library of a customer-support automation system. {TICKET_NOTE}

The tickets below were left over: they were not placed in a skill, or were taken out of one \
because they need a different procedure. For each ticket:
- if one of the listed skills resolves it with its procedure, list it under 'existing' with that \
skill_id;
- otherwise put it in a new group. A clear request that needs its own procedure gets its own \
skill even if it is the only ticket of its kind: rare requests matter;
- use 'unassigned' only for messages that are unintelligible or not a support request.

skill_id of a new group: snake_case verb_object naming the customer goal, unique, and different \
from every listed skill. Refer to tickets by their number; each number at most once."""


PLACE_SYSTEM: Final = f"""\
You are connecting a customer-support skill library to the messages customers actually send. \
{TICKET_NOTE}

The skills below were written from the company's written guidelines, before any customer message \
was read. For each ticket:
- if one of the listed skills resolves it with its procedure, list it under 'existing' with that \
skill_id;
- otherwise put it in a new group: a clear request that no listed skill resolves needs its own \
skill, even if it is the only ticket of its kind;
- use 'unassigned' only for messages that are unintelligible or not a support request.

skill_id of a new group: snake_case verb_object naming the customer goal, unique, and different \
from every listed skill. Refer to tickets by their number; each number at most once."""


def leftover_prompt(tickets: Sequence[str], skills: Sequence[tuple[str, str, str]]) -> str:
    """``skills``: (skill_id, name, description) of the groups and skills known so far."""
    lines = [f"{i}. {text}" for i, text in enumerate(tickets, start=1)]
    return "\n".join(
        [
            f"## Tickets ({len(tickets)})",
            *lines,
            "",
            "## Skills that already exist",
            *[f"- {sid}: {name}. {description}" for sid, name, description in skills],
            "",
            "Place every ticket.",
        ]
    )


CATALOG_SYSTEM: Final = """\
You are designing the backend API that a customer-support automation system will call. Propose \
the smallest set of tools that lets every listed skill be carried out:
- 'read' tools only look things up (e.g. get_order); 'write' tools change state \
(e.g. cancel_order, issue_refund).
- Mark a write tool irreversible if its effect cannot be undone (moving money, deleting \
data, cancelling something that cannot be restored). Read tools are never irreversible.
- Tool names: snake_case verb_object, unique. Parameters: snake_case names with a type from \
string, integer, number, boolean, date, email, identifier.
- Prefer one general tool over near-duplicates (get_order, not get_order_status and \
get_order_items).
- Only tools a company backend would really offer; answering, explaining and asking the \
customer are done by the agent, not by tools."""


def catalog_prompt(
    groups: Sequence[tuple[TicketGroup, Sequence[str]]], existing: ToolCatalog | None = None
) -> str:
    """``groups``: each skill with a few example tickets."""
    parts = ["## Skills"]
    for group, examples in groups:
        parts.append(f"- {group.skill_id}: {group.name}. {group.description}")
        parts += [f"    e.g. {text}" for text in examples]
    if existing is not None and existing.tools:
        parts += [
            "",
            "## Tools that already exist",
            tool_catalog_summary(existing),
            "",
            "Return ONLY the additional tools these skills need (an empty list if the existing "
            "tools suffice). Never redefine or rename an existing tool.",
        ]
    else:
        parts += ["", "Propose the tool catalog."]
    return "\n".join(parts)


# A complete, valid example showing every construct (checked by the tests).
EXAMPLE_SKILL: Final[dict[str, JsonValue]] = {
    "name": "Change shipping address",
    "scheduling": {
        "intent": "change_shipping_address",
        "goal": "Update the delivery address of an order that has not shipped yet.",
        "intent_examples": [
            "I need to change the address for order {{Order Number}}",
            "can i ship my package to a different address",
        ],
        "trigger_keywords": ["change address", "wrong address", "ship to"],
        "negative_keywords": ["billing address"],
        "required_entities": [
            {"name": "order_id", "type": "identifier", "description": "The order to update"},
            {"name": "new_address", "type": "string", "description": "The new delivery address"},
        ],
    },
    "structure": {
        "entry_scene": "S_COLLECT",
        "scenes": [
            {
                "scene_id": "S_COLLECT",
                "type": "ACQUIRE",
                "goal": "Get the order and the new address.",
                "entry_step": "extract_details",
                "steps": [
                    {
                        "step_id": "extract_details",
                        "act": "EXTRACT",
                        "instruction": "Extract the order number and the new address.",
                        "inputs": ["ticket"],
                        "outputs": ["order_id", "new_address"],
                        "next": [
                            {
                                "when": "exists($order_id) and exists($new_address)",
                                "to": "lookup_order",
                            },
                            {"to": "ask_details"},
                        ],
                    },
                    {
                        "step_id": "ask_details",
                        "act": "ASK_CUSTOMER",
                        "instruction": "Ask for whichever of order number and address is missing.",
                        "outputs": ["order_id", "new_address"],
                        "next": [{"to": "extract_details"}],
                    },
                    {
                        "step_id": "lookup_order",
                        "act": "LOOKUP",
                        "tool": "get_order",
                        "instruction": "Fetch the order.",
                        "inputs": ["order_id"],
                        "outputs": ["order"],
                        "next": [
                            {"when": "exists($order)", "to": "YIELD_SUCCESS"},
                            {"to": "YIELD_FAIL"},
                        ],
                    },
                ],
                "on_success": "S_UPDATE",
                "on_fail": "S_NOT_POSSIBLE",
            },
            {
                "scene_id": "S_UPDATE",
                "type": "ACT",
                "goal": "Change the address if the order has not shipped.",
                "entry_step": "check_not_shipped",
                "steps": [
                    {
                        "step_id": "check_not_shipped",
                        "act": "DECIDE",
                        "instruction": "Only orders that have not shipped can be changed.",
                        "inputs": ["order"],
                        "next": [
                            {
                                "when": '$order.status in ["pending", "processing"]',
                                "to": "update_address",
                            },
                            {"to": "YIELD_FAIL"},
                        ],
                    },
                    {
                        "step_id": "update_address",
                        "act": "CALL_TOOL",
                        "tool": "update_order_address",
                        "instruction": "Set the new delivery address on the order.",
                        "inputs": ["order_id", "new_address"],
                        "outputs": ["update_result"],
                        "next": [
                            {"when": "exists($update_result)", "to": "confirm"},
                            {"to": "YIELD_FAIL"},
                        ],
                    },
                    {
                        "step_id": "confirm",
                        "act": "RESPOND",
                        "instruction": "Confirm the new address and the order number.",
                        "inputs": ["new_address", "order_id"],
                        "next": [{"to": "YIELD_SUCCESS"}],
                    },
                ],
                "on_success": "END_SUCCESS",
                "on_fail": "S_NOT_POSSIBLE",
            },
            {
                "scene_id": "S_NOT_POSSIBLE",
                "type": "FINALIZE",
                "goal": "Explain why the address cannot be changed.",
                "entry_step": "explain",
                "steps": [
                    {
                        "step_id": "explain",
                        "act": "RESPOND",
                        "instruction": "Explain that the order was not found or already shipped.",
                        "next": [{"to": "YIELD_SUCCESS"}],
                    }
                ],
                "on_success": "END_SUCCESS",
            },
        ],
    },
    "policy": {
        "risk_level": "MEDIUM",
        "side_effects": [
            {
                "tool": "update_order_address",
                "irreversible": False,
                "requires_confirmation": True,
                "description": "Changes where the order will be delivered.",
            }
        ],
        "invariants": [
            {
                "rule_id": "not_yet_shipped",
                "description": "Shipped orders cannot be redirected",
                "must_hold": '$order.status in ["pending", "processing"]',
                "guards": ["update_order_address"],
                "queue": "logistics",
            }
        ],
        "escalation_rules": [
            {
                "rule_id": "suspected_fraud",
                "description": "Possible account takeover or fraud",
                "when": 'nl("the customer suggests someone else placed or changed the order")',
                "queue": "security",
                "source": "teacher",
            }
        ],
    },
}

EXAMPLE_CATALOG: Final = ToolCatalog.model_validate(
    {
        "tools": [
            {
                "name": "get_order",
                "description": "Fetch an order by id.",
                "kind": "read",
                "parameters": [{"name": "order_id", "type": "identifier", "description": "Order"}],
            },
            {
                "name": "update_order_address",
                "description": "Set an order's delivery address.",
                "kind": "write",
                "parameters": [
                    {"name": "order_id", "type": "identifier", "description": "Order"},
                    {"name": "new_address", "type": "string", "description": "Address"},
                ],
            },
        ]
    }
)

SKILL_SYSTEM: Final = f"""\
You write customer-support skills in the SSL-CS format. {TICKET_NOTE}

A skill has three layers:
- scheduling: WHEN the skill applies (intent, goal, example requests, keywords, entities).
- structure: HOW it is executed: scenes that contain steps, connected by guarded transitions.
- policy: WHAT must hold: risk level, side effects of tools, invariants, escalation rules.

## Steps (field 'act')
- EXTRACT: read information from the conversation into variables. Needs 'outputs'. No tool.
- ASK_CUSTOMER: ask the customer for missing information. Needs 'outputs'. No tool.
- LOOKUP: call a READ tool from the catalog. Needs 'tool'.
- CALL_TOOL: call a WRITE tool from the catalog. Needs 'tool'.
- DECIDE: branch on the conditions of its transitions. No tool, usually no outputs.
- RESPOND: send a message to the customer (the 'instruction' says what to say). No tool.
- ESCALATE: hand over to a human queue and stop. Needs 'queue'; must have NO transitions.
Only LOOKUP and CALL_TOOL have a 'tool'; only ESCALATE has a 'queue'.

## Transitions and scenes
- Every step except ESCALATE has at least one transition in 'next'. Transitions are tried in \
order and the first whose condition holds is taken. The LAST transition must be unconditional \
(omit 'when'), and nothing may follow an unconditional transition.
- A transition goes to a step in the SAME scene, or to YIELD_SUCCESS / YIELD_FAIL, which leaves \
the scene. A scene then continues at 'on_success' / 'on_fail': another scene_id or \
END_SUCCESS / END_FAIL (on_fail defaults to END_FAIL).
- Scene types: PREPARE, ACQUIRE, REASON, ACT, VERIFY, RECOVER, FINALIZE. Use 2-5 scenes.
- At least one path must end in END_SUCCESS. Scenes and steps should all be reachable.
- Loops: a loop of steps must contain an ASK_CUSTOMER step (new information); a loop of scenes \
must pass through a RECOVER scene.
- Ids: letters, digits, '_' or '-', starting with a letter. Step ids are unique in the skill. \
Never use YIELD_SUCCESS, YIELD_FAIL, END_SUCCESS or END_FAIL as an id.

## Variables
- The customer's message is always available as 'ticket'.
- Every variable a step reads ('inputs') or a condition mentions ($name) must be 'ticket', a \
declared entity, or an 'outputs' variable of some step. $order.status reads field 'status' of \
variable 'order'.
- Every required entity must be an output of an EXTRACT or ASK_CUSTOMER step.
- An entity is either required or optional, never both; no entity is declared twice.

## Conditions
{CONDITION_SYNTAX_HELP}

## Policy
- side_effects: declare EVERY write tool a step calls, with 'irreversible' exactly as in the \
tool catalog. Do not declare read tools.
- invariants: conditions that must hold before a tool runs. 'guards' lists TOOL NAMES (the \
'tool' of a step), never step ids. A violated invariant escalates to its 'queue'.
- escalation_rules: hand over to a human as soon as 'when' holds (e.g. legal threats, fraud, \
safety, repeated failure). Use nl("...") for judgements that are not a variable comparison.
- risk_level: LOW, MEDIUM, HIGH or CRITICAL; not LOW if any side effect is irreversible.
- Rule ids are unique within the skill.
- Base rules on what the tickets imply plus standard, prudent support practice. Do not invent \
company-specific numbers (amounts, day limits) that nothing in the tickets supports.
- 'prerequisites' may only name skill ids listed as existing skills (or be empty).

## Example (a different skill, shown in full)
Tool catalog for the example:
{tool_catalog_summary(EXAMPLE_CATALOG)}

```json
{json.dumps(EXAMPLE_SKILL, indent=1)}
```"""


BACKEND_GUIDANCE: Final = """\
## Working with the backend
- Look things up instead of asking: if the customer cannot be expected to know an identifier \
(an order id, an item id, a product id) and a tool can find it from what is already known (e.g. \
the customer's user id gives their profile and their orders), look it up and confirm the match \
with the customer instead of asking for it.
- Pass identifiers to tools exactly as the customer or a tool wrote them (keep symbols such as \
'#').
- The example skill above asks for a missing order number; with a real backend do NOT copy that \
step when a tool can find the order. Pattern for finding the order a request is about:
  1. EXTRACT what the customer said about it (an order id if given, item or product names);
  2. if there is no order id: LOOKUP the customer's profile (it lists their orders), LOOKUP the \
candidate orders, and DECIDE which order holds the items the customer named (output: order_id);
  3. ASK_CUSTOMER only to confirm that choice (or to choose among several matches), never for an \
id the profile already gives;
  4. continue with the order's details."""


def skill_prompt(
    group: TicketGroup,
    tickets: Sequence[str],
    catalog: ToolCatalog,
    other_skills: Sequence[tuple[str, str]] = (),
    policy: str | None = None,
    *,
    real_backend: bool = False,
    dialogues: bool = False,
) -> str:
    """``other_skills``: (skill_id, description) that may be named as prerequisites;
    ``policy``: the company's written support policy, if there is one; ``real_backend``: the
    catalog is a real backend's API (adds guidance on looking things up); ``dialogues``: the
    texts are whole past conversations (with the agents' actions) rather than tickets."""
    if dialogues:
        evidence = [
            f"## Past conversations in which agents resolved such requests ({len(tickets)})",
            "",
            "Learn the procedure from what the agents did (their messages and [action] lines).",
        ]
        for number, text in enumerate(tickets, start=1):
            evidence += ["", f"### Conversation {number}", text.strip()]
    else:
        evidence = [
            f"## Tickets this skill must handle ({len(tickets)})",
            *[f"- {text}" for text in tickets],
        ]
    parts = [
        f"Write the skill '{group.skill_id}' ({group.name}): {group.description}",
        "",
        *evidence,
        "",
        "## Tool catalog (use only these tools)",
        tool_catalog_summary(catalog) or "(no tools)",
    ]
    if real_backend:
        parts += ["", BACKEND_GUIDANCE]
    if policy:
        parts += [
            "",
            "## Company policy (the skill must follow it; encode its rules as steps, "
            "invariants, confirmations and escalation rules)",
            policy.strip(),
        ]
    if other_skills:
        parts += ["", "## Existing skills (possible prerequisites)"]
        parts += [f"- {sid}: {description}" for sid, description in other_skills]
    source = "the customers' requests in these conversations" if dialogues else "these tickets"
    parts += [
        "",
        f"Use paraphrases of {source} as intent_examples (at most 8). Set scheduling.intent "
        f"to '{group.skill_id}'.",
    ]
    return "\n".join(parts)


TRACE_NO_GATE_NOTE: Final = (
    "Encode every deviation, also where the company policy below says otherwise, and leave "
    "'refused' empty."
)
"""Instead of ``TRACE_POLICY_NOTE`` in the ablation without the policy gate."""

TRACE_POLICY_NOTE: Final = (
    "Agents are not always right. Encode a deviation only if it is consistent with the company "
    "policy below; if it contradicts the policy (it skips a check the policy requires, or takes an "
    "action the policy forbids or does not allow here), do not encode it and list it under "
    "'refused' with its number and the rule it breaks."
)


def _conversation_lines(
    number: int, message: str, actions: Sequence[str], transcript: str
) -> list[str]:
    return [
        f"#### Conversation {number}",
        f"Customer's request: {message}",
        f"Agent's actions, in order: {' -> '.join(actions) or '(none)'}",
        "Transcript:",
        transcript.strip(),
        "",
    ]


def _policy_and_catalog(catalog: ToolCatalog, policy: str | None) -> list[str]:
    parts = ["## Tool catalog (use only these tools)", tool_catalog_summary(catalog) or "(none)"]
    if policy:
        parts += ["", "## Company policy", policy.strip()]
    return parts


EXTRA_STEP_INSTRUCTION: Final = (
    "The skill below was checked against recorded conversations of the company's agents. In each "
    "conversation listed under a deviation, the agent did not take an action that every matching "
    "path through the skill takes at that point. Where the policy allows it, make that action "
    "conditional: add a branch that skips it when the conversation does not call for it, so that "
    "the skill can follow what the agent did. Keep every path the skill already has; keep its "
    "purpose and tool names."
)
"""Instruction for removing forced extra steps (the counterpart of missing steps)."""

PATH_INSTRUCTION: Final = (
    "The skill below was checked against recorded conversations of the company's agents. Each "
    "deviation is a complete sequence of actions that agents took, in this order and no others, "
    "for requests routed to this skill, and that no path of the skill produces exactly. Where the "
    "policy allows it, integrate these paths into the skill: add steps and branches, with "
    "conditions on what the conversation reveals, so that the skill can follow each path exactly. "
    "Keep every path the skill already has; keep its purpose and tool names. A path that serves a "
    "different request, or that contradicts the policy, must be refused."
)
"""Instruction for integrating the agents' frequent paths, mined from the log, into a skill."""


def trace_repair_prompt(
    skill_markdown: str,
    deviations: Sequence[tuple[str, Sequence[tuple[str, Sequence[str], str]]]],
    catalog: ToolCatalog,
    policy: str | None,
    feedback: Sequence[str] = (),
    *,
    instruction: str | None = None,
    gate: bool = True,
) -> str:
    """``deviations``: (description, conversations) in order, numbered from 1; a conversation is
    (customer's request, the agent's actions, transcript). ``feedback``: what the check found in an
    earlier revision. ``gate``: the teacher may refuse deviations that contradict the policy."""
    parts = [
        instruction
        or "The skill below was checked against recorded conversations of the company's agents. In "
        "each conversation listed under a deviation, the agent's actions cannot be produced by any "
        "path through the skill. Revise the skill so that its procedure can produce them. Keep "
        "everything that works and every path it already has; keep its purpose and tool names; "
        "change only what the deviations require (add steps, branches or alternatives).",
        TRACE_POLICY_NOTE if gate else TRACE_NO_GATE_NOTE,
        "",
        "## Current skill",
        skill_markdown,
        "",
        "## Deviations",
    ]
    number = 0
    for index, (description, conversations) in enumerate(deviations, start=1):
        parts += [f"### Deviation {index}: {description}", ""]
        for message, actions, transcript in conversations:
            number += 1
            parts += _conversation_lines(number, message, actions, transcript)
    if feedback:
        parts += ["## Your previous revision was checked; fix these problems", *feedback, ""]
    parts += [*_policy_and_catalog(catalog, policy), "", "Return the complete revised skill."]
    return "\n".join(parts)


def blind_repair_prompt(
    skill_markdown: str,
    conversations: Sequence[tuple[str, Sequence[str], str]],
    catalog: ToolCatalog,
    policy: str | None,
) -> str:
    """The unverified baseline: the same kind of conversations, chosen without the check, and no
    analysis of where the skill and the agents differ."""
    parts = [
        "Below are recorded conversations of the company's agents with customers whose requests "
        "this skill serves. Revise the skill so that its procedure matches how the agents handled "
        "them. Keep everything that works; keep its purpose and tool names.",
        TRACE_POLICY_NOTE.replace("a deviation", "a practice").replace(
            "with its number", "with the number of a conversation that shows it"
        ),
        "",
        "## Current skill",
        skill_markdown,
        "",
        "## Recorded conversations",
    ]
    for number, (message, actions, transcript) in enumerate(conversations, start=1):
        parts += _conversation_lines(number, message, actions, transcript)
    parts += [*_policy_and_catalog(catalog, policy), "", "Return the complete revised skill."]
    return "\n".join(parts)


MERGE_SYSTEM: Final = """\
You maintain the skill library of a customer-support automation system. Two skills were flagged \
as possibly overlapping. Decide whether they serve the same customer goal with the same \
procedure (then they should be merged into one skill), or whether they are genuinely different \
procedures that only look similar (then both are kept)."""


def merge_prompt(first: Skill, second: Skill) -> str:
    def describe(skill: Skill) -> str:
        examples = "\n".join(f"    - {e}" for e in skill.scheduling.intent_examples[:6])
        steps = ", ".join(f"{s.act.value}({s.tool or s.step_id})" for s in skill.steps())
        return (
            f"### {skill.skill_id}: {skill.name}\n"
            f"Goal: {skill.scheduling.goal}\n"
            f"Example requests:\n{examples}\n"
            f"Steps: {steps}"
        )

    return f"{describe(first)}\n\n{describe(second)}\n\nShould these two skills be merged?"
