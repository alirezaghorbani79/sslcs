"""Execution state of one ticket moving through one skill, and its append-only trace.

Transitions return a new ``ExecutionState``. The executor decides which transition to take; this
module records them and rejects any transition after the execution has finished.
"""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, JsonValue

from sslcs.domain.base import Frozen
from sslcs.domain.ids import ID, VAR, QueueName, RuleId, SceneId, SkillId, StepId, ToolName, VarName
from sslcs.domain.skill import Skill


class Outcome(StrEnum):
    RESOLVED = "resolved"
    """The skill reached END_SUCCESS."""
    ESCALATED = "escalated"
    """Handed to a human queue (ESCALATE step, escalation rule, or violated invariant)."""
    FAILED = "failed"
    """END_FAIL, no matching transition, step budget exhausted, or an unrecoverable error."""
    AWAITING_CUSTOMER = "awaiting_customer"
    """The agent asked the customer for information and the conversation continues later."""


class Position(Frozen):
    scene_id: Annotated[SceneId, ID]
    step_id: Annotated[StepId, ID]


class StepEntered(Frozen):
    kind: Literal["step_entered"] = "step_entered"
    position: Position


class BindingSet(Frozen):
    kind: Literal["binding_set"] = "binding_set"
    name: Annotated[VarName, VAR]
    value: JsonValue


class BindingCleared(Frozen):
    kind: Literal["binding_cleared"] = "binding_cleared"
    name: Annotated[VarName, VAR]
    reason: str


class ToolInvoked(Frozen):
    kind: Literal["tool_invoked"] = "tool_invoked"
    tool: Annotated[ToolName, ID]
    arguments: dict[str, JsonValue]
    result: JsonValue = None
    error: str | None = None


class MessageSent(Frozen):
    kind: Literal["message_sent"] = "message_sent"
    text: str


class PolicyFired(Frozen):
    kind: Literal["policy_fired"] = "policy_fired"
    rule_id: Annotated[RuleId, ID]
    queue: Annotated[QueueName, ID]
    reason: str


class Finished(Frozen):
    kind: Literal["finished"] = "finished"
    outcome: Outcome
    reason: str
    queue: Annotated[QueueName, ID] | None = None


type TraceEvent = Annotated[
    StepEntered | BindingSet | BindingCleared | ToolInvoked | MessageSent | PolicyFired | Finished,
    Field(discriminator="kind"),
]


class ExecutionFinishedError(RuntimeError):
    """Raised when a transition is attempted on an execution that already finished."""


class ExecutionState(Frozen):
    skill_id: Annotated[SkillId, ID]
    skill_version: Annotated[int, Field(ge=1)]
    position: Position | None
    """``None`` once the execution has finished."""
    bindings: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    steps_taken: Annotated[int, Field(ge=0)] = 0
    outcome: Outcome | None = None
    trace: tuple[TraceEvent, ...] = ()

    @classmethod
    def start(cls, skill: Skill, bindings: dict[str, JsonValue] | None = None) -> "ExecutionState":
        scene, step = skill.entry()
        position = Position(scene_id=scene.scene_id, step_id=step.step_id)
        state = cls(skill_id=skill.skill_id, skill_version=skill.version, position=position)
        for name, value in (bindings or {}).items():
            state = state.bind(VarName(name), value)
        return state.model_copy(
            update={"steps_taken": 1, "trace": (*state.trace, StepEntered(position=position))}
        )

    @property
    def finished(self) -> bool:
        return self.outcome is not None

    def _require_running(self) -> None:
        if self.finished:
            raise ExecutionFinishedError(f"execution of {self.skill_id!r} already {self.outcome}")

    def _with(self, event: TraceEvent, **update: object) -> "ExecutionState":
        return self.model_copy(update={**update, "trace": (*self.trace, event)})

    def bind(self, name: VarName, value: JsonValue) -> "ExecutionState":
        self._require_running()
        event = BindingSet(name=name, value=value)  # validates the variable name
        return self._with(event, bindings={**self.bindings, name: value})

    def unbind(self, name: VarName, reason: str) -> "ExecutionState":
        """Forget a value (e.g. one a tool has just rejected); unknown names are ignored."""
        self._require_running()
        if name not in self.bindings:
            return self
        rest = {k: v for k, v in self.bindings.items() if k != name}
        return self._with(BindingCleared(name=name, reason=reason), bindings=rest)

    def move_to(self, position: Position) -> "ExecutionState":
        self._require_running()
        return self._with(
            StepEntered(position=position), position=position, steps_taken=self.steps_taken + 1
        )

    def record(self, event: ToolInvoked | MessageSent | PolicyFired) -> "ExecutionState":
        self._require_running()
        return self._with(event)

    def finish(
        self, outcome: Outcome, reason: str, queue: QueueName | None = None
    ) -> "ExecutionState":
        self._require_running()
        if (outcome is Outcome.ESCALATED) != (queue is not None):
            raise ValueError("a queue is required exactly when the outcome is ESCALATED")
        event = Finished(outcome=outcome, reason=reason, queue=queue)
        return self._with(event, outcome=outcome, position=None)

    def visited(self) -> list[Position]:
        return [e.position for e in self.trace if isinstance(e, StepEntered)]
