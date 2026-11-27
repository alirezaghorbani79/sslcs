"""Readable views of a skill: a Mermaid flowchart and a Markdown review document for people, and
a compact text for the small model's context window.

All are derived from the skill and never parsed back.
"""

from sslcs.domain.condition_syntax import render_condition
from sslcs.domain.conditions import Always
from sslcs.domain.ids import SceneId, StepId
from sslcs.domain.layers import ActType, Scene, SceneTerminal, Step, StepTerminal
from sslcs.domain.skill import Skill


def _escape(text: str) -> str:
    """Escape text for a quoted Mermaid label."""
    return text.replace('"', "#quot;").replace("|", "#124;").replace("\n", " ")


def to_mermaid(skill: Skill) -> str:
    """Flowchart with one subgraph per scene, steps as nodes, and guarded edges.

    Node ids are generated (``n0``, ``g0`` ...) so arbitrary skill ids can never break the syntax.
    """
    node: dict[str, str] = {}
    for i, step in enumerate(skill.steps()):
        node[step.step_id] = f"n{i}"
    lines = ["flowchart TD"]
    lines += [f'  {t.value}(["{t.value}"])' for t in SceneTerminal]
    lines += ['  ESCALATED[["ESCALATED"]]']
    for i, scene in enumerate(skill.structure.scenes):
        title = _escape(f"{scene.scene_id} · {scene.type}: {scene.goal}")
        lines.append(f'  subgraph g{i}["{title}"]')
        for step in scene.steps:
            label = _escape(f"{step.act}: {step.instruction}")
            if step.tool is not None:
                label += f" [{step.tool}]"
            shape = ('{{"', '"}}') if step.act is ActType.DECIDE else ('["', '"]')
            lines.append(f"    {node[step.step_id]}{shape[0]}{label}{shape[1]}")
        lines.append("  end")
    _, entry_step = skill.entry()
    lines.append(f"  START((start)) --> {node[entry_step.step_id]}")
    scene_entry: dict[str, str] = {s.scene_id: node[s.entry_step] for s in skill.structure.scenes}
    terminals = {t.value for t in SceneTerminal}

    def exit_to(target: str) -> str:
        return target if target in terminals else scene_entry[target]

    for scene in skill.structure.scenes:
        for step in scene.steps:
            source = node[step.step_id]
            if step.act is ActType.ESCALATE:
                lines.append(f'  {source} -->|"{step.queue}"| ESCALATED')
            for transition in step.next:
                match str(transition.to):
                    case StepTerminal.YIELD_SUCCESS:
                        target = exit_to(str(scene.on_success))
                    case StepTerminal.YIELD_FAIL:
                        target = exit_to(str(scene.on_fail))
                    case step_id if step_id in terminals:  # a step that ends the skill
                        target = step_id
                    case step_id:
                        target = node[step_id]
                if isinstance(transition.when, Always):
                    lines.append(f"  {source} --> {target}")
                else:
                    label = _escape(render_condition(transition.when))
                    lines.append(f'  {source} -->|"{label}"| {target}')
    return "\n".join(lines) + "\n"


def to_markdown(skill: Skill) -> str:
    """A review document: what triggers the skill, what it does, and what rules constrain it."""
    sch, pol = skill.scheduling, skill.policy
    out = [
        f"# {skill.name} (`{skill.skill_id}` v{skill.version}, {skill.status})",
        "",
        f"**Goal:** {sch.goal}  ",
        f"**Intent:** `{sch.intent}`  ",
        f"**Origin:** {skill.provenance.origin}",
        "",
        "## When it applies (scheduling)",
        "",
        "Example requests:",
        *[f"- {example}" for example in sch.intent_examples],
    ]
    if sch.trigger_keywords:
        out += ["", "Trigger keywords: " + ", ".join(f"`{k}`" for k in sch.trigger_keywords)]
    if sch.negative_keywords:
        out += ["", "Does **not** apply to: " + ", ".join(f"`{k}`" for k in sch.negative_keywords)]
    entities = [(e, "required") for e in sch.required_entities]
    entities += [(e, "optional") for e in sch.optional_entities]
    if entities:
        out += ["", "| Entity | Type | Required | Description |", "|---|---|---|---|"]
        out += [f"| `{e.name}` | {e.type} | {kind} | {e.description} |" for e, kind in entities]
    if sch.prerequisites:
        out += ["", "Prerequisites: " + ", ".join(f"`{p}`" for p in sch.prerequisites)]

    out += ["", "## What it does (structure)", "", "```mermaid", to_mermaid(skill).rstrip(), "```"]

    out += ["", "## Rules (policy)", "", f"**Risk level:** {pol.risk_level}", ""]
    if pol.pitfalls:
        out += ["Pitfalls:", *[f"- {pitfall}" for pitfall in pol.pitfalls], ""]
    if pol.side_effects:
        out += ["| Tool | Irreversible | Needs confirmation | Effect |", "|---|---|---|---|"]
        out += [
            f"| `{e.tool}` | {'yes' if e.irreversible else 'no'} | "
            f"{'yes' if e.requires_confirmation else 'no'} | {e.description} |"
            for e in pol.side_effects
        ]
        out.append("")
    if pol.invariants:
        out.append("Must hold before acting:")
        out += [
            f"- **{inv.rule_id}** - {inv.description}: `{render_condition(inv.must_hold)}` "
            f"before {', '.join(f'`{g}`' for g in inv.guards)}, otherwise escalate to "
            f"`{inv.queue}` _({inv.source})_"
            for inv in pol.invariants
        ]
        out.append("")
    if pol.escalation_rules:
        out.append("Escalate to a human when:")
        out += [
            f"- **{rule.rule_id}** - {rule.description}: `{render_condition(rule.when)}` "
            f"→ `{rule.queue}` _({rule.source})_"
            for rule in pol.escalation_rules
        ]
        out.append("")
    warnings = skill.warnings()
    if warnings:
        out += ["## Review warnings", "", *[f"- {w}" for w in warnings], ""]
    return "\n".join(out).rstrip() + "\n"


_ACT_LABEL = {
    ActType.EXTRACT: "note",
    ActType.LOOKUP: "look up",
    ActType.CALL_TOOL: "ACTION",
    ActType.DECIDE: "decide",
    ActType.ASK_CUSTOMER: "ask the customer",
    ActType.RESPOND: "reply",
    ActType.ESCALATE: "hand over",
}


def to_prompt(skill: Skill, *, logical: bool = True) -> str:
    """Compact text of the skill for the executor's context: goal, numbered steps with where each
    leads, and (if ``logical``) the policy rules. Routing fields are left out."""
    structure, pol = skill.structure, skill.policy
    scenes = {sc.scene_id: sc for sc in structure.scenes}
    order = [structure.entry_scene, *(s for s in scenes if s != structure.entry_scene)]
    steps: list[tuple[Scene, Step]] = []
    for scene_id in order:
        scene = scenes[scene_id]
        steps += [(scene, st) for st in scene.steps if st.step_id == scene.entry_step]
        steps += [(scene, st) for st in scene.steps if st.step_id != scene.entry_step]
    number = {step.step_id: i for i, (_, step) in enumerate(steps, start=1)}

    def scene_exit(target: str) -> str:
        if target == SceneTerminal.END_SUCCESS:
            return "done"
        if target == SceneTerminal.END_FAIL:
            return "stop (cannot be done)"
        return str(number[scenes[SceneId(target)].entry_step])

    def where(scene_target: str, scene: Scene) -> str:
        if scene_target == StepTerminal.YIELD_SUCCESS:
            return scene_exit(str(scene.on_success))
        if scene_target == StepTerminal.YIELD_FAIL:
            return scene_exit(str(scene.on_fail))
        return str(number[StepId(scene_target)])

    out = [f"### Skill: {skill.name}", f"Goal: {skill.scheduling.goal}", "Steps:"]
    for i, (scene, step) in enumerate(steps, start=1):
        tool = f" `{step.tool}`" if step.tool else ""
        line = f"{i}. [{_ACT_LABEL[step.act]}{tool}] {step.instruction}"
        branches = [
            (f"if {render_condition(t.when)}: " if not isinstance(t.when, Always) else "else: ")
            + where(str(t.to), scene)
            for t in step.next
        ]
        if len(branches) == 1 and branches[0].startswith("else: "):
            line += f" -> {branches[0].removeprefix('else: ')}"
        elif branches:
            line += " -> " + "; ".join(branches)
        out.append(line)
    if logical:
        rules = [f"- Pitfall: {pitfall.rstrip('.')}." for pitfall in pol.pitfalls]
        rules += [
            f"- Before `{e.tool}`: get the customer's explicit yes"
            + (" (it cannot be undone)." if e.irreversible else ".")
            for e in pol.side_effects
            if e.requires_confirmation
        ]
        rules += [
            f"- Before {', '.join(f'`{g}`' for g in inv.guards)}: {inv.description.rstrip('.')}."
            for inv in pol.invariants
        ]
        rules += [
            f"- Hand over to a human if: {rule.description.rstrip('.')}."
            for rule in pol.escalation_rules
        ]
        out += ["Rules:", *(rules or ["- none beyond the policy"])]
    return "\n".join(out) + "\n"
