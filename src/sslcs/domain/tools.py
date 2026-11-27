"""The shared tool catalog: the backend API every skill of a library must use.

Skills name tools; the catalog defines them once (parameters, read vs. write, reversibility), so
the same action has one name across the library and a skill's policy layer can be checked against
what the tool really does.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import model_validator

from sslcs.domain.base import Frozen
from sslcs.domain.ids import ID, NON_EMPTY, VAR, ToolName, VarName
from sslcs.domain.layers import ActType, EntityType
from sslcs.domain.skill import Skill


class ToolKind(StrEnum):
    READ = "read"
    """Only reads state (lookups); safe to call at any time."""
    WRITE = "write"
    """Changes state (refunds, cancellations, account changes)."""


class ToolParam(Frozen):
    name: Annotated[VarName, VAR]
    type: EntityType
    description: Annotated[str, NON_EMPTY]
    required: bool = True
    is_list: bool = False
    """The argument is a list of values of ``type`` (e.g. several item ids at once)."""


class ToolDef(Frozen):
    name: Annotated[ToolName, ID]
    description: Annotated[str, NON_EMPTY]
    kind: ToolKind
    irreversible: bool = False
    parameters: tuple[ToolParam, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.irreversible and self.kind is ToolKind.READ:
            raise ValueError(f"read-only tool {self.name!r} cannot be irreversible")
        names = [p.name for p in self.parameters]
        if len(names) != len(set(names)):
            raise ValueError(f"tool {self.name!r} declares a parameter twice")
        return self


class ToolCatalog(Frozen):
    tools: tuple[ToolDef, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [t.name for t in self.tools]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate tool names in catalog: {dupes}")
        return self

    def names(self) -> frozenset[ToolName]:
        return frozenset(t.name for t in self.tools)

    def get(self, name: str) -> ToolDef | None:
        return next((t for t in self.tools if t.name == name), None)

    def extend(self, additions: "ToolCatalog") -> "ToolCatalog":
        """Add new tools; a name that already exists must refer to an identical definition."""
        merged = list(self.tools)
        for tool in additions.tools:
            existing = self.get(tool.name)
            if existing is None:
                merged.append(tool)
            elif existing != tool:
                raise ValueError(f"tool {tool.name!r} already exists with a different definition")
        return ToolCatalog(tools=tuple(merged))


def check_tool_usage(skill: Skill, catalog: ToolCatalog) -> list[str]:
    """Problems with how ``skill`` uses the catalog (empty list = consistent)."""
    problems: list[str] = []
    declared = {effect.tool: effect for effect in skill.policy.side_effects}
    for step in skill.steps():
        if step.tool is None:
            continue
        tool = catalog.get(step.tool)
        where = f"step {step.step_id!r}"
        if tool is None:
            known = ", ".join(sorted(catalog.names())) or "(empty catalog)"
            problems.append(f"{where} uses unknown tool {step.tool!r}; available tools: {known}")
            continue
        if step.act is ActType.LOOKUP and tool.kind is ToolKind.WRITE:
            problems.append(
                f"{where} is a LOOKUP but {tool.name!r} changes state; use CALL_TOOL for it"
            )
        if step.act is ActType.CALL_TOOL and tool.kind is ToolKind.READ:
            problems.append(f"{where} is a CALL_TOOL but {tool.name!r} is read-only; use LOOKUP")
        if tool.kind is ToolKind.WRITE and tool.name not in declared:
            problems.append(
                f"{where} calls write tool {tool.name!r}, which must be declared in "
                f"policy.side_effects (irreversible={str(tool.irreversible).lower()})"
            )
    for name, effect in declared.items():
        tool = catalog.get(name)
        if tool is None:
            problems.append(f"policy.side_effects names unknown tool {name!r}")
        elif effect.irreversible != tool.irreversible:
            problems.append(
                f"policy.side_effects[{name!r}].irreversible must be "
                f"{str(tool.irreversible).lower()} (as defined in the tool catalog)"
            )
    for invariant in skill.policy.invariants:
        problems += [
            f"invariant {invariant.rule_id!r} guards unknown tool {guard!r}"
            for guard in invariant.guards
            if catalog.get(guard) is None
        ]
    return problems


def tool_catalog_summary(catalog: ToolCatalog) -> str:
    """Compact, human- and LLM-readable listing of the catalog."""
    lines: list[str] = []
    for tool in catalog.tools:
        params = ", ".join(
            f"{p.name}: {f'list[{p.type}]' if p.is_list else p.type}{'' if p.required else '?'}"
            for p in tool.parameters
        )
        flags = tool.kind.value + (", irreversible" if tool.irreversible else "")
        lines.append(f"- {tool.name}({params}) [{flags}]: {tool.description}")
    return "\n".join(lines)
