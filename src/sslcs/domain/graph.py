"""Well-formedness checks for a skill's layers.

Checks return every problem found, not just the first, so a repair loop can fix a generated skill
in one round. ``ERROR`` issues make a skill invalid; ``WARNING`` issues do not block it.
"""

from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum

from sslcs.domain.base import Frozen
from sslcs.domain.conditions import (
    Always,
    Compare,
    CompareOp,
    Condition,
    Const,
    Scalar,
    Var,
    referenced_variables,
    walk,
)
from sslcs.domain.ids import SceneId, SkillId, StepId, ToolName, VarName
from sslcs.domain.layers import (
    BINDING_ACTS,
    BUILTIN_VARS,
    RESERVED_IDS,
    TOOL_ACTS,
    ActType,
    PolicyLayer,
    RiskLevel,
    Scene,
    SceneTerminal,
    SceneType,
    SchedulingLayer,
    Step,
    StructuralLayer,
)


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


class IssueCode(StrEnum):
    # structural
    DUPLICATE_SCENE = "duplicate_scene"
    DUPLICATE_STEP = "duplicate_step"
    RESERVED_ID = "reserved_id"
    UNKNOWN_ENTRY_SCENE = "unknown_entry_scene"
    UNKNOWN_ENTRY_STEP = "unknown_entry_step"
    UNKNOWN_STEP_TARGET = "unknown_step_target"
    UNKNOWN_SCENE_TARGET = "unknown_scene_target"
    MISSING_TRANSITIONS = "missing_transitions"
    ESCALATE_HAS_TRANSITIONS = "escalate_has_transitions"
    ESCALATE_WITHOUT_QUEUE = "escalate_without_queue"
    QUEUE_ON_NON_ESCALATE = "queue_on_non_escalate"
    TOOL_REQUIRED = "tool_required"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    OUTPUTS_REQUIRED = "outputs_required"
    NO_FALLBACK_TRANSITION = "no_fallback_transition"
    UNREACHABLE_TRANSITION = "unreachable_transition"
    UNREACHABLE_SCENE = "unreachable_scene"
    UNREACHABLE_STEP = "unreachable_step"
    NO_SUCCESS_PATH = "no_success_path"
    SCENE_CYCLE_WITHOUT_RECOVER = "scene_cycle_without_recover"
    STEP_CYCLE_WITHOUT_ASK = "step_cycle_without_ask"
    UNDEFINED_VARIABLE = "undefined_variable"
    # scheduling
    ENTITY_BOTH_REQUIRED_AND_OPTIONAL = "entity_both_required_and_optional"
    DUPLICATE_ENTITY = "duplicate_entity"
    SELF_PREREQUISITE = "self_prerequisite"
    REQUIRED_ENTITY_NEVER_BOUND = "required_entity_never_bound"
    # policy
    DUPLICATE_RULE = "duplicate_rule"
    DUPLICATE_SIDE_EFFECT = "duplicate_side_effect"
    UNUSED_SIDE_EFFECT = "unused_side_effect"
    UNUSED_GUARD = "unused_guard"
    UNDECLARED_SIDE_EFFECT = "undeclared_side_effect"
    RISK_UNDERSTATED = "risk_understated"


class Issue(Frozen):
    code: IssueCode
    severity: Severity
    location: str
    """Dotted path to the offending element, e.g. ``structure.S_ACT.issue_refund``."""
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.code} at {self.location}: {self.message}"


def _error(code: IssueCode, location: str, message: str) -> Issue:
    return Issue(code=code, severity=Severity.ERROR, location=location, message=message)


def _warning(code: IssueCode, location: str, message: str) -> Issue:
    return Issue(code=code, severity=Severity.WARNING, location=location, message=message)


def _duplicates[T](items: Iterable[T]) -> list[T]:
    seen: set[T] = set()
    dupes: list[T] = []
    for item in items:
        if item in seen and item not in dupes:
            dupes.append(item)
        seen.add(item)
    return dupes


def _reachable[N](start: N, edges: Mapping[N, Iterable[N]]) -> set[N]:
    seen: set[N] = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(edges.get(node, ()))
    return seen


def _cycles[N](edges: Mapping[N, Iterable[N]]) -> list[set[N]]:
    """Strongly connected components that contain a cycle (Tarjan's algorithm)."""
    index: dict[N, int] = {}
    low: dict[N, int] = {}
    on_stack: set[N] = set()
    stack: list[N] = []
    components: list[set[N]] = []
    counter = 0

    def visit(node: N) -> None:
        nonlocal counter
        index[node] = low[node] = counter
        counter += 1
        stack.append(node)
        on_stack.add(node)
        for succ in edges.get(node, ()):
            if succ not in index:
                visit(succ)
                low[node] = min(low[node], low[succ])
            elif succ in on_stack:
                low[node] = min(low[node], index[succ])
        if low[node] == index[node]:
            component: set[N] = set()
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component.add(member)
                if member == node:
                    break
            if len(component) > 1 or node in edges.get(node, ()):
                components.append(component)

    for node in list(edges):
        if node not in index:
            visit(node)
    return components


def compared_constants(
    structure: StructuralLayer, policy: PolicyLayer
) -> dict[VarName, list[Scalar]]:
    """Constants each plain (undotted) variable is compared with by ``==``, ``!=``, ``in`` or
    ``not in``, in order of first use."""
    found: dict[VarName, list[Scalar]] = {}
    for _, condition in iter_conditions(structure, policy):
        for node in walk(condition):
            if not isinstance(node, Compare) or node.op not in (
                CompareOp.EQ,
                CompareOp.NE,
                CompareOp.IN,
                CompareOp.NOT_IN,
            ):
                continue
            for var, const in ((node.left, node.right), (node.right, node.left)):
                if not isinstance(var, Var) or not isinstance(const, Const) or "." in var.path:
                    continue
                values = const.value if isinstance(const.value, tuple) else (const.value,)
                known = found.setdefault(VarName(var.path), [])
                known.extend(v for v in values if v is not None and v not in known)
    return {name: values for name, values in found.items() if values}


def iter_steps(structure: StructuralLayer) -> Iterator[tuple[Scene, Step]]:
    for scene in structure.scenes:
        for step in scene.steps:
            yield scene, step


def iter_conditions(
    structure: StructuralLayer, policy: PolicyLayer
) -> Iterator[tuple[str, Condition]]:
    """Every condition in the skill, with its location."""
    for scene, step in iter_steps(structure):
        for i, transition in enumerate(step.next):
            yield f"structure.{scene.scene_id}.{step.step_id}.next[{i}]", transition.when
    for invariant in policy.invariants:
        yield f"policy.invariants.{invariant.rule_id}", invariant.must_hold
    for rule in policy.escalation_rules:
        yield f"policy.escalation_rules.{rule.rule_id}", rule.when


def _step_shape(scene: Scene, step: Step) -> Iterator[Issue]:
    loc = f"structure.{scene.scene_id}.{step.step_id}"
    if step.act in TOOL_ACTS and step.tool is None:
        yield _error(IssueCode.TOOL_REQUIRED, loc, f"{step.act} steps must name a tool")
    if step.act not in TOOL_ACTS and step.tool is not None:
        yield _error(IssueCode.TOOL_NOT_ALLOWED, loc, f"{step.act} steps cannot call a tool")
    if step.act in BINDING_ACTS and not step.outputs:
        yield _error(IssueCode.OUTPUTS_REQUIRED, loc, f"{step.act} steps must declare outputs")
    if step.act is ActType.ESCALATE:
        if step.next:
            yield _error(IssueCode.ESCALATE_HAS_TRANSITIONS, loc, "ESCALATE ends execution")
        if step.queue is None:
            yield _error(IssueCode.ESCALATE_WITHOUT_QUEUE, loc, "ESCALATE steps must name a queue")
        return
    if step.queue is not None:
        yield _error(IssueCode.QUEUE_ON_NON_ESCALATE, loc, "only ESCALATE steps take a queue")
    if not step.next:
        yield _error(IssueCode.MISSING_TRANSITIONS, loc, "step has no outgoing transition")
        return
    for i, transition in enumerate(step.next[:-1]):
        if isinstance(transition.when, Always):
            yield _error(
                IssueCode.UNREACHABLE_TRANSITION,
                f"{loc}.next[{i + 1}]",
                "transitions after an unconditional one can never be taken",
            )
            break
    if not isinstance(step.next[-1].when, Always):
        yield _warning(
            IssueCode.NO_FALLBACK_TRANSITION,
            loc,
            "last transition is conditional; execution fails if no condition matches",
        )


def _scene_graph(scene: Scene) -> Iterator[Issue]:
    loc = f"structure.{scene.scene_id}"
    step_ids = {step.step_id for step in scene.steps}
    if scene.entry_step not in step_ids:
        yield _error(
            IssueCode.UNKNOWN_ENTRY_STEP, loc, f"entry step {scene.entry_step!r} not in scene"
        )
    edges: dict[StepId, list[StepId]] = {}
    for step in scene.steps:
        edges[step.step_id] = []
        for transition in step.next:
            target = str(transition.to)
            if target in RESERVED_IDS:
                continue
            if target not in step_ids:
                yield _error(
                    IssueCode.UNKNOWN_STEP_TARGET,
                    f"{loc}.{step.step_id}",
                    f"transition to unknown step {target!r} (steps cannot jump across scenes)",
                )
                continue
            edges[step.step_id].append(StepId(target))
    if scene.entry_step in step_ids:
        reachable = _reachable(scene.entry_step, edges)
        for step in scene.steps:
            if step.step_id not in reachable:
                yield _warning(IssueCode.UNREACHABLE_STEP, f"{loc}.{step.step_id}", "unreachable")
    acts = {step.step_id: step.act for step in scene.steps}
    for component in _cycles(edges):
        if not any(acts[s] is ActType.ASK_CUSTOMER for s in component):
            yield _error(
                IssueCode.STEP_CYCLE_WITHOUT_ASK,
                loc,
                f"loop {sorted(component)} gathers no new information (needs an ASK_CUSTOMER step)",
            )


def _can_yield_success(scene: Scene) -> bool:
    return any(str(t.to) == "YIELD_SUCCESS" for step in scene.steps for t in step.next)


def _can_yield_fail(scene: Scene) -> bool:
    return any(str(t.to) == "YIELD_FAIL" for step in scene.steps for t in step.next)


def _step_edges(scene: Scene) -> dict[StepId, list[StepId]]:
    ids = {step.step_id for step in scene.steps}
    return {
        step.step_id: [StepId(str(t.to)) for t in step.next if str(t.to) in ids]
        for step in scene.steps
    }


def _scene_edges(structure: StructuralLayer) -> dict[SceneId, list[SceneId]]:
    ids = {scene.scene_id for scene in structure.scenes}
    return {
        scene.scene_id: [
            SceneId(str(target))
            for target in (scene.on_success, scene.on_fail)
            if str(target) in ids
        ]
        for scene in structure.scenes
    }


def has_loop(structure: StructuralLayer) -> bool:
    """True if any step-level or scene-level cycle exists."""
    return bool(_cycles(_scene_edges(structure))) or any(
        _cycles(_step_edges(scene)) for scene in structure.scenes
    )


def check_structure(structure: StructuralLayer) -> list[Issue]:
    issues: list[Issue] = []
    scene_ids = [scene.scene_id for scene in structure.scenes]
    step_ids = [step.step_id for _, step in iter_steps(structure)]
    issues += [
        _error(IssueCode.DUPLICATE_SCENE, f"structure.{s}", "duplicate scene id")
        for s in _duplicates(scene_ids)
    ]
    issues += [
        _error(IssueCode.DUPLICATE_STEP, f"structure.*.{s}", "step ids must be unique in a skill")
        for s in _duplicates(step_ids)
    ]
    issues += [
        _error(IssueCode.RESERVED_ID, f"structure.{i}", f"{i!r} is a reserved terminal name")
        for i in (*scene_ids, *step_ids)
        if i in RESERVED_IDS
    ]
    if structure.entry_scene not in scene_ids:
        issues.append(
            _error(IssueCode.UNKNOWN_ENTRY_SCENE, "structure", f"unknown {structure.entry_scene!r}")
        )
    for scene, step in iter_steps(structure):
        issues += _step_shape(scene, step)
    for scene in structure.scenes:
        issues += _scene_graph(scene)

    known = set(scene_ids)
    edges: dict[SceneId, list[SceneId]] = {}
    success_sources: set[SceneId] = set()
    for scene in structure.scenes:
        exits = (
            (scene.on_success, _can_yield_success(scene)),
            (scene.on_fail, _can_yield_fail(scene)),
        )
        edges[scene.scene_id] = []
        for target, possible in exits:
            name = str(target)
            if name in RESERVED_IDS:
                if name == SceneTerminal.END_SUCCESS and possible:
                    success_sources.add(scene.scene_id)
                continue
            if name not in known:
                issues.append(
                    _error(
                        IssueCode.UNKNOWN_SCENE_TARGET,
                        f"structure.{scene.scene_id}",
                        f"exit to unknown scene {name!r}",
                    )
                )
            elif possible:
                edges[scene.scene_id].append(SceneId(name))

    if structure.entry_scene in known:
        reachable = _reachable(structure.entry_scene, edges)
        issues += [
            _warning(IssueCode.UNREACHABLE_SCENE, f"structure.{s}", "unreachable from entry scene")
            for s in scene_ids
            if s not in reachable
        ]
        if not reachable & success_sources:
            issues.append(
                _error(
                    IssueCode.NO_SUCCESS_PATH, "structure", "no execution path reaches END_SUCCESS"
                )
            )
    types = {scene.scene_id: scene.type for scene in structure.scenes}
    for component in _cycles(edges):
        if not any(types[s] is SceneType.RECOVER for s in component):
            issues.append(
                _error(
                    IssueCode.SCENE_CYCLE_WITHOUT_RECOVER,
                    "structure",
                    f"scene loop {sorted(component)} must pass through a RECOVER scene",
                )
            )
    return issues


def bound_variables(scheduling: SchedulingLayer, structure: StructuralLayer) -> frozenset[VarName]:
    """Every binding the skill can produce: builtins, declared entities, and step outputs."""
    names: set[VarName] = set(BUILTIN_VARS)
    names.update(e.name for e in (*scheduling.required_entities, *scheduling.optional_entities))
    names.update(out for _, step in iter_steps(structure) for out in step.outputs)
    return frozenset(names)


def tools_used(structure: StructuralLayer) -> frozenset[ToolName]:
    return frozenset(step.tool for _, step in iter_steps(structure) if step.tool is not None)


def check_scheduling(skill_id: SkillId, scheduling: SchedulingLayer) -> list[Issue]:
    issues: list[Issue] = []
    required = [e.name for e in scheduling.required_entities]
    optional = [e.name for e in scheduling.optional_entities]
    issues += [
        _error(IssueCode.DUPLICATE_ENTITY, f"scheduling.entities.{n}", "entity declared twice")
        for n in (*_duplicates(required), *_duplicates(optional))
    ]
    issues += [
        _error(
            IssueCode.ENTITY_BOTH_REQUIRED_AND_OPTIONAL,
            f"scheduling.entities.{n}",
            "entity is both required and optional",
        )
        for n in sorted(set(required) & set(optional))
    ]
    if skill_id in scheduling.prerequisites:
        issues.append(
            _error(IssueCode.SELF_PREREQUISITE, "scheduling.prerequisites", "skill requires itself")
        )
    return issues


def check_data_flow(
    scheduling: SchedulingLayer, structure: StructuralLayer, policy: PolicyLayer
) -> list[Issue]:
    """Every variable read must be bound *somewhere* in the skill.

    Binding order along each path is a runtime concern: an unbound read makes a condition
    ``UNKNOWN`` and the executor handles it, so this static check stays path-insensitive.
    """
    issues: list[Issue] = []
    bound = bound_variables(scheduling, structure)
    for scene, step in iter_steps(structure):
        issues += [
            _error(
                IssueCode.UNDEFINED_VARIABLE,
                f"structure.{scene.scene_id}.{step.step_id}.inputs",
                f"input {name!r} is never bound",
            )
            for name in step.inputs
            if name not in bound
        ]
    for location, condition in iter_conditions(structure, policy):
        issues += [
            _error(IssueCode.UNDEFINED_VARIABLE, location, f"condition reads unbound ${name}")
            for name in sorted(referenced_variables(condition) - bound)
        ]
    binders = {out for _, s in iter_steps(structure) if s.act in BINDING_ACTS for out in s.outputs}
    issues += [
        _warning(
            IssueCode.REQUIRED_ENTITY_NEVER_BOUND,
            f"scheduling.required_entities.{e.name}",
            "no EXTRACT / ASK_CUSTOMER step outputs this required entity",
        )
        for e in scheduling.required_entities
        if e.name not in binders
    ]
    return issues


def check_policy(structure: StructuralLayer, policy: PolicyLayer) -> list[Issue]:
    issues: list[Issue] = []
    rule_ids = [r.rule_id for r in (*policy.invariants, *policy.escalation_rules)]
    issues += [
        _error(IssueCode.DUPLICATE_RULE, f"policy.{r}", "duplicate rule id")
        for r in _duplicates(rule_ids)
    ]
    effect_tools = [e.tool for e in policy.side_effects]
    issues += [
        _error(IssueCode.DUPLICATE_SIDE_EFFECT, f"policy.side_effects.{t}", "declared twice")
        for t in _duplicates(effect_tools)
    ]
    used = tools_used(structure)
    issues += [
        _warning(
            IssueCode.UNUSED_SIDE_EFFECT, f"policy.side_effects.{t}", "no step calls this tool"
        )
        for t in effect_tools
        if t not in used
    ]
    issues += [
        # an invariant guarding a tool no step calls would never be enforced
        _error(
            IssueCode.UNUSED_GUARD,
            f"policy.invariants.{inv.rule_id}",
            f"guards {t!r}, but no step calls a tool with that name (guards are tool names)",
        )
        for inv in policy.invariants
        for t in inv.guards
        if t not in used
    ]
    issues += [
        _warning(
            IssueCode.UNDECLARED_SIDE_EFFECT,
            f"structure.{scene.scene_id}.{step.step_id}",
            f"CALL_TOOL {step.tool!r} has no side-effect declaration in the policy layer",
        )
        for scene, step in iter_steps(structure)
        if step.act is ActType.CALL_TOOL and step.tool not in effect_tools
    ]
    if policy.risk_level is RiskLevel.LOW and any(e.irreversible for e in policy.side_effects):
        issues.append(
            _warning(
                IssueCode.RISK_UNDERSTATED,
                "policy.risk_level",
                "risk is LOW but the skill has irreversible side effects",
            )
        )
    return issues


def check_layers(
    skill_id: SkillId,
    scheduling: SchedulingLayer,
    structure: StructuralLayer,
    policy: PolicyLayer,
) -> list[Issue]:
    """All checks for one skill, errors and warnings, in a stable order."""
    return [
        *check_scheduling(skill_id, scheduling),
        *check_structure(structure),
        *check_data_flow(scheduling, structure, policy),
        *check_policy(structure, policy),
    ]
