"""The three layers of an SSL-CS skill.

Adapted from the Scheduling-Structural-Logical representation of Liang et al. (arXiv 2604.24026):

* **Scheduling**: when the skill applies (intent, keywords, entities, prerequisites).
* **Structural**: how it executes, as typed scenes containing typed steps joined by guarded
  transitions.
* **Policy** (SSL's logical layer): risk level, side effects, invariants and escalation rules.

Unlike SSL, steps are nested inside their scene, a scene exits through ``on_success`` /
``on_fail``, and step action types are specific to support work.
"""

from enum import StrEnum
from typing import Annotated, Final

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.condition_syntax import ConditionExpr
from sslcs.domain.conditions import Always
from sslcs.domain.ids import (
    ID,
    NON_EMPTY,
    VAR,
    QueueName,
    RuleId,
    SceneId,
    SkillId,
    StepId,
    ToolName,
    VarName,
)

type Text = Annotated[str, NON_EMPTY]


class EntityType(StrEnum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    DATE = "date"
    EMAIL = "email"
    IDENTIFIER = "identifier"


class EntitySpec(Frozen):
    name: Annotated[VarName, VAR]
    type: EntityType
    description: Text


class SchedulingLayer(Frozen):
    intent: Annotated[str, ID]
    """Canonical intent label, e.g. ``request_refund``."""
    goal: Text
    intent_examples: Annotated[tuple[Text, ...], Field(min_length=1)]
    """Representative customer phrasings (the paper's ``intent_signature``)."""
    trigger_keywords: tuple[Text, ...] = ()
    negative_keywords: tuple[Text, ...] = ()
    """Keywords signalling the skill does *not* apply (e.g. "refund status" for refunds)."""
    required_entities: tuple[EntitySpec, ...] = ()
    optional_entities: tuple[EntitySpec, ...] = ()
    prerequisites: tuple[Annotated[SkillId, ID], ...] = ()
    """Skills that must have completed first in the same conversation (e.g. authentication)."""
    tags: tuple[Text, ...] = ()


class SceneType(StrEnum):
    """Closed scene vocabulary from the SSL paper."""

    PREPARE = "PREPARE"
    ACQUIRE = "ACQUIRE"
    REASON = "REASON"
    ACT = "ACT"
    VERIFY = "VERIFY"
    RECOVER = "RECOVER"
    FINALIZE = "FINALIZE"


class ActType(StrEnum):
    """Customer-support step actions (mapping to the paper's ``act_type`` in parentheses)."""

    EXTRACT = "EXTRACT"
    """Extract entities from the conversation into bindings (INFER)."""
    LOOKUP = "LOOKUP"
    """Read-only tool / database query (READ)."""
    CALL_TOOL = "CALL_TOOL"
    """Tool call that may change external state (CALL_TOOL / WRITE)."""
    DECIDE = "DECIDE"
    """Branch on the step's transition conditions; no model output needed (COMPARE / SELECT)."""
    ASK_CUSTOMER = "ASK_CUSTOMER"
    """Ask the customer for missing information and bind the answer (REQUEST)."""
    RESPOND = "RESPOND"
    """Send a message to the customer (NOTIFY)."""
    ESCALATE = "ESCALATE"
    """Hand the ticket to a human queue; terminates execution (TRANSFER)."""


TOOL_ACTS: Final = frozenset({ActType.LOOKUP, ActType.CALL_TOOL})
BINDING_ACTS: Final = frozenset({ActType.EXTRACT, ActType.ASK_CUSTOMER})
"""Actions whose purpose is to bind variables; they must declare outputs."""


class StepTerminal(StrEnum):
    """Targets that leave the current scene."""

    YIELD_SUCCESS = "YIELD_SUCCESS"
    YIELD_FAIL = "YIELD_FAIL"


class SceneTerminal(StrEnum):
    """Targets that end the skill."""

    END_SUCCESS = "END_SUCCESS"
    END_FAIL = "END_FAIL"


RESERVED_IDS: Final = frozenset(t.value for t in (*StepTerminal, *SceneTerminal))

BUILTIN_VARS: Final = frozenset({VarName("ticket")})
"""Bindings the runtime provides before any step runs (``ticket`` = the customer's message)."""


class StepTransition(Frozen):
    """Guarded edge to a step in the same scene or out of the scene. First match wins."""

    when: ConditionExpr = Always()
    to: Annotated[StepId, ID] | StepTerminal


class Step(Frozen):
    step_id: Annotated[StepId, ID]
    act: ActType
    instruction: Text
    """What the executor model should do in this step, in plain language."""
    tool: Annotated[ToolName, ID] | None = None
    queue: Annotated[QueueName, ID] | None = None
    """Human queue to hand over to; only for ESCALATE steps."""
    inputs: tuple[Annotated[VarName, VAR], ...] = ()
    outputs: tuple[Annotated[VarName, VAR], ...] = ()
    next: tuple[StepTransition, ...] = ()


class Scene(Frozen):
    scene_id: Annotated[SceneId, ID]
    type: SceneType
    goal: Text
    entry_step: Annotated[StepId, ID]
    steps: Annotated[tuple[Step, ...], Field(min_length=1)]
    on_success: Annotated[SceneId, ID] | SceneTerminal
    on_fail: Annotated[SceneId, ID] | SceneTerminal = SceneTerminal.END_FAIL


class StructuralLayer(Frozen):
    entry_scene: Annotated[SceneId, ID]
    scenes: Annotated[tuple[Scene, ...], Field(min_length=1)]


class RiskLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RuleSource(StrEnum):
    """Where a rule came from; written policy outranks model analysis during review."""

    POLICY_DOC = "policy_doc"
    TEACHER = "teacher"
    OPERATOR = "operator"


class SideEffect(Frozen):
    tool: Annotated[ToolName, ID]
    irreversible: bool
    description: Text
    requires_confirmation: bool = False
    """The customer must explicitly confirm before this tool is called."""


class Invariant(Frozen):
    """A business rule that must hold before the guarded tools run; a violation escalates."""

    rule_id: Annotated[RuleId, ID]
    description: Text
    must_hold: ConditionExpr
    guards: Annotated[tuple[Annotated[ToolName, ID], ...], Field(min_length=1)]
    queue: Annotated[QueueName, ID]
    source: RuleSource = RuleSource.POLICY_DOC


class EscalationRule(Frozen):
    """Hand the ticket to a human as soon as ``when`` becomes true, at any point of execution."""

    rule_id: Annotated[RuleId, ID]
    description: Text
    when: ConditionExpr
    queue: Annotated[QueueName, ID]
    source: RuleSource = RuleSource.POLICY_DOC


class PolicyLayer(Frozen):
    risk_level: RiskLevel
    side_effects: tuple[SideEffect, ...] = ()
    invariants: tuple[Invariant, ...] = ()
    escalation_rules: tuple[EscalationRule, ...] = ()
    pitfalls: tuple[Text, ...] = ()
    """The traps of this kind of request, in plain words ("refund only to the order's original
    payment method"): what a small model following the skill gets wrong without being told."""
