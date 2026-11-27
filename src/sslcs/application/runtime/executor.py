"""The graph executor: walks one skill for one ticket.

The executor owns the position in the skill graph and every transition: conditions are evaluated in
code, first match wins, scene exits follow ``on_success`` / ``on_fail``. The small model only does
the language work of a step (``StepActor``), so it cannot skip or invent steps; ``guide.py`` is the
model-tracked alternative. The policy guard runs after every binding change and before every
guarded tool.

An execution is a ``Session`` that pauses at every customer message, question and tool call.
``run`` drives it with a channel and a tool runtime; ``start`` returns it for turn-based callers.
"""

import json
from collections import Counter
from collections.abc import Generator, Sequence
from typing import Annotated, Final

from pydantic import Field, JsonValue

from sslcs.application.runtime.actor import StepActor
from sslcs.application.runtime.policy import PolicyDecision, PolicyGuard
from sslcs.application.runtime.session import (
    Ask,
    CallTool,
    Reply,
    Request,
    Say,
    Session,
    drive,
    expect_text,
    expect_tool_result,
)
from sslcs.domain.base import Frozen
from sslcs.domain.conditions import Bindings, Truth, evaluate
from sslcs.domain.ids import QueueName, SceneId, StepId, VarName
from sslcs.domain.layers import ActType, Scene, SceneTerminal, Step, StepTerminal
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog, ToolKind
from sslcs.domain.trace import (
    ExecutionState,
    Finished,
    MessageSent,
    Outcome,
    PolicyFired,
    Position,
    ToolInvoked,
)
from sslcs.ports.llm import Message, Usage
from sslcs.ports.runtime import CustomerChannel, ToolRuntime

CONFIRMATION: Final = "the customer explicitly agrees to go ahead"

type _Steps[R] = Generator[Request, Reply, R]


class ExecutorConfig(Frozen):
    max_steps: Annotated[int, Field(ge=1)] = 40
    """Upper bound on steps entered; guards against loops that never make progress."""
    max_step_visits: Annotated[int, Field(ge=1)] = 3
    """How often the same step may run without progress: visits that start with the same
    bindings as the step's previous visit (asking again and learning nothing new). A visit after
    new information arrived does not count, so a customer may give details over several turns."""


class ExecutionResult(Frozen):
    skill_id: str
    outcome: Outcome
    reason: str
    queue: QueueName | None
    messages: tuple[str, ...]
    """Everything sent to the customer, in order."""
    state: ExecutionState
    usage: Usage


class GraphExecutor:
    def __init__(
        self,
        actor: StepActor,
        tools: ToolRuntime | None,
        catalog: ToolCatalog,
        config: ExecutorConfig | None = None,
    ) -> None:
        """``tools`` may be ``None`` for callers that only use ``start`` and run tools."""
        self._actor = actor
        self._tools = tools
        self._catalog = catalog
        self._config = config or ExecutorConfig()

    def start(
        self, skill: Skill, ticket: Ticket, history: Sequence[Message] = ()
    ) -> Session[ExecutionResult]:
        """The execution as a pausable session; nothing runs until the first ``next``.

        ``history``: the conversation before ``ticket`` (an earlier request of the same customer),
        shown to the model as context so the customer need not repeat themselves.
        """
        run = _Run(
            actor=self._actor,
            catalog=self._catalog,
            config=self._config,
            skill=skill,
            ticket=ticket,
            history=history,
        )
        return run.execute()

    def run(self, skill: Skill, ticket: Ticket, channel: CustomerChannel) -> ExecutionResult:
        if self._tools is None:
            raise ValueError("this executor has no tool runtime: drive start() yourself")
        return drive(self.start(skill, ticket), channel, self._tools)


class _Run:
    """The mutable bookkeeping of one execution (state itself is immutable and replaced)."""

    def __init__(
        self,
        *,
        actor: StepActor,
        catalog: ToolCatalog,
        config: ExecutorConfig,
        skill: Skill,
        ticket: Ticket,
        history: Sequence[Message] = (),
    ) -> None:
        self.actor = actor
        self.catalog = catalog
        self.config = config
        self.skill = skill
        self.conversation: list[Message] = [*history, Message.user(ticket.text)]
        self.messages: list[str] = []
        self.visits: Counter[StepId] = Counter()
        """Visits per step that made no progress (see ``ExecutorConfig.max_step_visits``)."""
        self.seen_at: dict[StepId, str] = {}
        """The bindings (canonical JSON) when each step was last entered."""
        self.rejected: dict[VarName, list[JsonValue]] = {}
        """Values a lookup tool rejected, per variable; never bound again, so the skill's other
        path is taken (e.g. name and zip code after a wrong email)."""
        self.usage_before = actor.usage
        self.state = ExecutionState.start(skill, {"ticket": ticket.text})
        self.guard = PolicyGuard(
            skill.policy, judge=self._judge, escalation_judge=self._judge_with_evidence
        )

    def _judge(self, statement: str, bindings: Bindings) -> bool | None:
        return self.actor.judge(statement, self.conversation, bindings)

    def _judge_with_evidence(self, statement: str, bindings: Bindings) -> bool | None:
        return self.actor.judge_with_evidence(statement, self.conversation)

    def _hear(self, reply: Reply) -> str | None:
        text = expect_text(reply)
        if text is not None:
            self.conversation.append(Message.user(text))
        return text

    def _send(self, text: str) -> _Steps[bool]:
        """Deliver a message. Returns True if the customer replied (turn-based callers)."""
        if not text:
            return False
        self.messages.append(text)
        self.conversation.append(Message.assistant(text))
        self.state = self.state.record(MessageSent(text=text))
        return self._hear((yield Say(text=text))) is not None

    def _ask_customer(self, question: str) -> _Steps[str | None]:
        """Send a question and wait for the reply (``None``: the customer cannot answer now)."""
        self.messages.append(question)
        self.state = self.state.record(MessageSent(text=question))
        self.conversation.append(Message.assistant(question))
        return self._hear((yield Ask(question=question)))

    def _bind_all(self, values: dict[str, JsonValue]) -> None:
        for name, value in values.items():
            if value in self.rejected.get(VarName(name), []):
                continue  # re-extracted from the conversation, but a tool already rejected it
            self.state = self.state.bind(VarName(name), value)

    def _outcomes(self) -> tuple[list[str], list[str]]:
        """(successful calls of tools that change something, failed tool calls), in order."""
        changes: list[str] = []
        failures: list[str] = []
        for event in self.state.trace:
            if not isinstance(event, ToolInvoked):
                continue
            call = f"{event.tool}({json.dumps(event.arguments, ensure_ascii=False, default=str)})"
            if event.error is not None:
                failures.append(f"{call} failed: {event.error}")
                continue
            tool = self.catalog.get(event.tool)
            if tool is not None and tool.kind is not ToolKind.READ:
                changes.append(f"{call} succeeded")
        return changes, failures

    def _reject_inputs(self, tool: str, arguments: dict[str, JsonValue], error: str) -> None:
        """Forget every bound scalar value the failed lookup was called with."""
        used = [v for v in arguments.values() if isinstance(v, str | int | float)]
        for name, value in list(self.state.bindings.items()):
            if name == "ticket" or not isinstance(value, str | int | float) or value not in used:
                continue
            self.rejected.setdefault(VarName(name), []).append(value)
            self.state = self.state.unbind(VarName(name), f"{tool} rejected it: {error}")

    def _finish(self, outcome: Outcome, reason: str, queue: QueueName | None = None) -> None:
        self.state = self.state.finish(outcome, reason, queue)

    def _escalate(self, decision: PolicyDecision) -> None:
        self.state = self.state.record(
            PolicyFired(rule_id=decision.rule_id, queue=decision.queue, reason=decision.reason)
        )
        self._finish(
            Outcome.ESCALATED, f"policy {decision.rule_id}: {decision.reason}", decision.queue
        )

    def _check_escalation(self, *, include_nl: bool) -> bool:
        decision = self.guard.escalation(self.state.bindings, include_nl=include_nl)
        if decision is not None:
            self._escalate(decision)
            return True
        return False

    def execute(self) -> _Steps[ExecutionResult]:
        config = self.config
        self._check_escalation(include_nl=True)  # the opening message itself may require a human
        while not self.state.finished:
            position = self.state.position
            assert position is not None
            if self.state.steps_taken > config.max_steps:
                self._finish(Outcome.FAILED, f"step budget of {config.max_steps} exhausted")
                break
            scene, step = self.skill.step(position.step_id)
            snapshot = json.dumps(self.state.bindings, sort_keys=True, default=str)
            if self.seen_at.get(step.step_id, snapshot) == snapshot:
                self.visits[step.step_id] += 1  # first visit, or nothing new since the last one
            self.seen_at[step.step_id] = snapshot
            if self.visits[step.step_id] > config.max_step_visits:
                self._finish(Outcome.FAILED, f"step {step.step_id} repeated without progress")
                break
            new_customer_text = yield from self._run_step(scene, step)
            if self.state.finished:
                break
            if self._check_escalation(include_nl=new_customer_text):
                break
            self._follow_transition(scene, step)
        usage = self.actor.usage
        spent = Usage(
            input_tokens=usage.input_tokens - self.usage_before.input_tokens,
            output_tokens=usage.output_tokens - self.usage_before.output_tokens,
            latency_s=round(usage.latency_s - self.usage_before.latency_s, 3),
        )
        final = self.state.trace[-1]
        assert isinstance(final, Finished)
        return ExecutionResult(
            skill_id=self.skill.skill_id,
            outcome=final.outcome,
            reason=final.reason,
            queue=final.queue,
            messages=tuple(self.messages),
            state=self.state,
            usage=spent,
        )

    def _run_step(self, scene: Scene, step: Step) -> _Steps[bool]:
        """Perform the step's action. Returns True if new customer text arrived."""
        actor = self.actor
        bindings = self.state.bindings
        match step.act:
            case ActType.EXTRACT:
                self._bind_all(actor.extract(self.skill, step, self.conversation, bindings))
            case ActType.ASK_CUSTOMER:
                question = actor.question(self.skill, step, self.conversation, bindings)
                if (yield from self._ask_customer(question)) is None:
                    self._finish(Outcome.AWAITING_CUSTOMER, f"asked the customer ({step.step_id})")
                    return False
                self._bind_all(actor.extract(self.skill, step, self.conversation, bindings))
                return True
            case ActType.LOOKUP | ActType.CALL_TOOL:
                return (yield from self._run_tool(step))
            case ActType.RESPOND:
                changes, failures = self._outcomes()
                reply = actor.reply(
                    self.skill,
                    step,
                    self.conversation,
                    bindings,
                    actions=changes,
                    failures=failures,
                )
                return (yield from self._send(reply))
            case ActType.ESCALATE:
                assert step.queue is not None  # guaranteed by the skill validator
                self._finish(Outcome.ESCALATED, step.instruction, step.queue)
            case ActType.DECIDE:
                # the transitions are the decision; a step that declares outputs also works
                # them out (e.g. which variant to exchange to) for the steps that follow
                if step.outputs:
                    self._bind_all(actor.decide(self.skill, step, self.conversation, bindings))
        return False

    def _run_tool(self, step: Step) -> _Steps[bool]:
        actor = self.actor
        assert step.tool is not None
        tool = self.catalog.get(step.tool)
        if tool is None:
            self._finish(Outcome.FAILED, f"tool {step.tool!r} is not in the catalog")
            return False
        new_customer_text = False
        if step.act is ActType.CALL_TOOL:
            decision = self.guard.before_tool(tool.name, self.state.bindings)
            if decision is not None:
                self._escalate(decision)
                return False
            effect = self.guard.confirmation_needed(tool.name)
            if effect is not None:
                question = actor.confirmation(
                    self.skill,
                    step,
                    self.conversation,
                    self.state.bindings,
                    tool=tool,
                    effect=effect,
                )
                if (yield from self._ask_customer(question)) is None:
                    self._finish(Outcome.AWAITING_CUSTOMER, f"confirmation needed for {tool.name}")
                    return False
                new_customer_text = True
                if actor.judge(CONFIRMATION, self.conversation, self.state.bindings) is not True:
                    self._finish(Outcome.FAILED, f"the customer did not confirm {tool.name}")
                    return new_customer_text
        arguments = actor.tool_arguments(
            self.skill, step, tool, self.conversation, self.state.bindings
        )
        result = expect_tool_result((yield CallTool(tool=tool.name, arguments=arguments)))
        self.state = self.state.record(
            ToolInvoked(
                tool=tool.name, arguments=arguments, result=result.output, error=result.error
            )
        )
        if result.ok and step.outputs:
            self.state = self.state.bind(step.outputs[0], result.output)
        elif not result.ok and step.act is ActType.LOOKUP:
            self._reject_inputs(tool.name, arguments, result.error or "error")
        return new_customer_text

    def _follow_transition(self, scene: Scene, step: Step) -> None:
        target = self._first_matching(step)
        if target is None:
            self._finish(Outcome.FAILED, f"no transition of step {step.step_id} applies")
            return
        if target not in (StepTerminal.YIELD_SUCCESS, StepTerminal.YIELD_FAIL):
            self.state = self.state.move_to(
                Position(scene_id=scene.scene_id, step_id=StepId(target))
            )
            return
        exit_to = scene.on_success if target == StepTerminal.YIELD_SUCCESS else scene.on_fail
        if exit_to == SceneTerminal.END_SUCCESS:
            self._finish(Outcome.RESOLVED, f"completed {scene.scene_id}")
        elif exit_to == SceneTerminal.END_FAIL:
            self._finish(Outcome.FAILED, f"scene {scene.scene_id} ended unsuccessfully")
        else:
            next_scene = self.skill.scene(SceneId(str(exit_to)))
            self.state = self.state.move_to(
                Position(scene_id=next_scene.scene_id, step_id=next_scene.entry_step)
            )

    def _first_matching(self, step: Step) -> str | None:
        for transition in step.next:
            if evaluate(transition.when, self.state.bindings, self._judge) is Truth.TRUE:
                return str(transition.to)
        return None
