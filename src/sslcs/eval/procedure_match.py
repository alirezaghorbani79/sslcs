"""Check whether routed skills contain the gold procedure, without execution.

1. A skill is a graph of steps; a walk from entry to end produces the tools of its LOOKUP and
   CALL_TOOL steps, and ESCALATE produces the benchmark's hand-over tool.
2. A task's requests are routed to skills in the order the customer states them.
3. ``ordered`` is the longest prefix of the gold writes that one walk per routed skill, chained,
   reproduces as a subsequence; ``write_recall`` / ``read_recall`` count gold tools any routed
   skill uses.

The prefix is found by a search over (step, matched prefix) states, so loops need no enumeration.
Matching is by tool name and order only, and a skill contains a sequence if some walk produces
it regardless of transition conditions, so scores are an upper bound. ``oracle`` routing uses the
best skill for every request.

``exact`` requires some chained walk to produce exactly the gold sequence. It suits gold that
lists every action (ABCD); for τ-bench, whose gold lists only writes, use ``ordered``.
"""

import heapq
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Protocol

from pydantic import Field

from sslcs.domain.base import Frozen
from sslcs.domain.condition_syntax import render_condition
from sslcs.domain.conditions import Always
from sslcs.domain.layers import TOOL_ACTS, ActType, SceneTerminal, Step, StepTerminal
from sslcs.domain.skill import Skill

type Node = tuple[str, str]
"""(scene id, step id)."""
type Cond = tuple[str, str]
"""A branch condition as (key, text): equal keys mean the same condition. A written condition is
its own key; a fallback ("otherwise") is keyed by its step, since it differs from step to step."""

_END = ("", "")
"""Every end of a skill (END_SUCCESS, END_FAIL, a hand-over, a step without transitions)."""


_NONE: Cond = ("", "")


def _merge_branches(targets: Sequence[Node], whens: Sequence[Cond]) -> list[Cond]:
    """Each target's condition, the branches that lead to the same step joined with "or"; none
    when every branch leads to the same step, or when one of them is unconditional."""
    if len(set(targets)) == 1:
        return [_NONE] * len(targets)
    by_target: dict[Node, list[Cond]] = {}
    for target, when in zip(targets, whens, strict=True):
        by_target.setdefault(target, []).append(when)
    merged: list[Cond] = []
    for target in targets:
        conds = list(dict.fromkeys(by_target[target]))
        if any(not key for key, _ in conds):
            merged.append(_NONE)
        else:
            merged.append((" or ".join(k for k, _ in conds), " or ".join(x for _, x in conds)))
    return merged


def _minimal(alternatives: Sequence[tuple[Cond, ...]]) -> tuple[tuple[str, ...], ...]:
    """The alternatives with repeats (as sets) and redundant ones dropped: one that contains every
    condition of another adds nothing to an "or". An unconditional alternative absorbs the rest."""
    if any(not a for a in alternatives):
        return ((),)
    keys = [frozenset(k for k, _ in a) for a in alternatives]
    sets = list(dict.fromkeys(keys))
    first = {k: a for k, a in zip(reversed(keys), reversed(alternatives), strict=True)}
    kept = [first[s] for s in sets if not any(other < s for other in sets)]
    return tuple(tuple(text for _, text in a) for a in kept)


class SkillGraph:
    """A skill's steps as a graph whose nodes produce tools (see the module docstring)."""

    def __init__(self, skill: Skill, *, handoff: str) -> None:
        self.skill_id = skill.skill_id
        scenes = {str(scene.scene_id): scene for scene in skill.structure.scenes}
        steps_of = {
            scene.scene_id: {str(step.step_id) for step in scene.steps}
            for scene in skill.structure.scenes
        }
        self._tool: dict[Node, str | None] = {}
        self._next: dict[Node, list[Node]] = {}
        self._when: dict[Node, list[Cond]] = {}  # each target's condition (empty: unconditional)
        self._handoff = handoff

        def enter(target: str) -> Node:
            if (
                target in (SceneTerminal.END_SUCCESS, SceneTerminal.END_FAIL)
                or target not in scenes
            ):
                return _END
            return (target, scenes[target].entry_step)

        for scene in skill.structure.scenes:
            for step in scene.steps:
                node = (scene.scene_id, step.step_id)
                self._tool[node] = self._produces(step)
                if step.act is ActType.ESCALATE or not step.next:
                    self._next[node] = [_END]
                    self._when[node] = [_NONE]
                    continue
                targets: list[Node] = []
                whens: list[Cond] = []
                for transition in step.next:
                    if not isinstance(transition.when, Always):
                        text = render_condition(transition.when)
                        whens.append((text, text))
                    elif any(key for key, _ in whens):  # a fallback: no earlier branch applied
                        whens.append((f"otherwise@{scene.scene_id}/{step.step_id}", "otherwise"))
                    else:
                        whens.append(_NONE)
                    target = str(transition.to)
                    if target == StepTerminal.YIELD_SUCCESS:
                        targets.append(enter(str(scene.on_success)))
                    elif target == StepTerminal.YIELD_FAIL:
                        targets.append(enter(str(scene.on_fail)))
                    elif target in steps_of[scene.scene_id]:
                        targets.append((scene.scene_id, target))
                    else:  # a step that ends the skill directly (END_SUCCESS / END_FAIL)
                        targets.append(_END)
                self._next[node] = targets
                self._when[node] = _merge_branches(targets, whens)
        self._start = enter(str(skill.structure.entry_scene))

    def _produces(self, step: Step) -> str | None:
        if step.act is ActType.ESCALATE:
            return self._handoff
        if step.act in TOOL_ACTS:
            return step.tool
        return None

    def tools(self) -> frozenset[str]:
        """Every tool some walk produces (the tools of the steps reachable from the entry)."""
        seen: set[Node] = set()
        stack = [self._start]
        while stack:
            node = stack.pop()
            if node == _END or node in seen:
                continue
            seen.add(node)
            stack += self._next[node]
        return frozenset(tool for node in seen if (tool := self._tool[node]) is not None)

    def reach(self, gold: Sequence[str], start: int = 0) -> int:
        """The longest prefix of ``gold`` matched at the end of some walk, given that the first
        ``start`` gold tools are already matched. Monotone in ``start``."""
        best = start
        seen: set[tuple[Node, int]] = set()
        stack = [(self._start, start)]
        while stack:
            node, position = stack.pop()
            if node == _END:
                best = max(best, position)
                continue
            if (node, position) in seen:
                continue
            seen.add((node, position))
            tool = self._tool[node]
            if tool is not None and position < len(gold) and tool == gold[position]:
                position += 1  # greedy subsequence matching is optimal
            stack += [(target, position) for target in self._next[node]]
        return best

    def fewest_extras(self, gold: Sequence[str]) -> tuple[tuple[str, int], ...] | None:
        """The extra tools of the walk that reproduces all of ``gold`` with the fewest tools the
        agent did not use: (tool, gold actions matched before it), in walk order. Empty if some walk
        produces exactly ``gold``; ``None`` if no walk reproduces it."""
        heap: list[tuple[int, int, Node, int, tuple[tuple[str, int], ...]]] = [
            (0, 0, self._start, 0, ())
        ]
        best: dict[tuple[Node, int], int] = {}
        pushed = 0
        while heap:
            cost, _, node, position, extras = heapq.heappop(heap)
            if node == _END:
                if position == len(gold):
                    return extras
                continue
            if best.get((node, position), cost + 1) <= cost:
                continue
            best[(node, position)] = cost
            tool = self._tool[node]
            added: tuple[tuple[str, int], ...] = ()
            if tool is not None:
                if position < len(gold) and tool == gold[position]:
                    position += 1
                else:
                    added = ((tool, position),)
            for target in self._next[node]:
                pushed += 1
                heapq.heappush(heap, (cost + len(added), pushed, target, position, extras + added))
        return None

    def walks(self, *, visits: int = 2, limit: int = 60) -> tuple[tuple[str, ...], ...]:
        """The distinct tool sequences of the walks that enter no step more than ``visits`` times,
        shortest first, at most ``limit`` of them (a skill as a list of action paths)."""
        found = self._explore(visits, limit)
        return tuple(sorted(found, key=lambda w: (len(w), w))[:limit])

    def walk_conditions(
        self, *, visits: int = 2, limit: int = 60
    ) -> dict[tuple[str, ...], tuple[tuple[str, ...], ...]]:
        """Each of ``walks`` with every distinct set of conditions under which some walk produces
        it: the conditions of the transitions taken, in order (unconditional ones left out). A path
        is taken if any one of its sets holds."""
        found = self._explore(visits, limit)
        return {w: _minimal(found[w]) for w in self.walks(visits=visits, limit=limit)}

    def _explore(self, visits: int, limit: int) -> dict[tuple[str, ...], list[tuple[Cond, ...]]]:
        found: dict[tuple[str, ...], list[tuple[Cond, ...]]] = {}
        count: dict[Node, int] = defaultdict(int)
        produced: list[str] = []
        conditions: list[Cond] = []
        budget = [limit * 50]  # walks explored, so that a skill with many loops still ends

        def go(node: Node) -> None:
            if budget[0] <= 0:
                return
            if node == _END:
                budget[0] -= 1
                alternatives = found.setdefault(tuple(produced), [])
                if tuple(conditions) not in alternatives:
                    alternatives.append(tuple(conditions))
                return
            if count[node] >= visits:
                return
            count[node] += 1
            tool = self._tool[node]
            if tool is not None:
                produced.append(tool)
            whens: dict[Node, Cond] = {}
            for target, when in zip(self._next[node], self._when[node], strict=True):
                whens.setdefault(target, when)  # the first transition to a target decides
            for target in dict.fromkeys(self._next[node]):
                when = whens.get(target, _NONE)
                if when[0]:
                    conditions.append(when)
                go(target)
                if when[0]:
                    conditions.pop()
            if tool is not None:
                produced.pop()
            count[node] -= 1

        go(self._start)
        return found

    def ends(self, gold: Sequence[str], start: int = 0) -> frozenset[int]:
        """Every position ``q`` such that some walk produces exactly ``gold[start:q]``: each tool
        a walk produces must be the next gold tool, none may be skipped or added."""
        found: set[int] = set()
        seen: set[tuple[Node, int]] = set()
        stack = [(self._start, start)]
        while stack:
            node, position = stack.pop()
            if node == _END:
                found.add(position)
                continue
            if (node, position) in seen:
                continue
            seen.add((node, position))
            tool = self._tool[node]
            if tool is not None:
                if position >= len(gold) or tool != gold[position]:
                    continue  # this walk produces a tool the agent did not use here
                position += 1
            stack += [(target, position) for target in self._next[node]]
        return frozenset(found)


class Procedure(Protocol):
    """Anything that produces tool sequences: a skill's graph, or one fixed sequence."""

    def tools(self) -> frozenset[str]: ...

    def reach(self, gold: Sequence[str], start: int = 0) -> int: ...

    def ends(self, gold: Sequence[str], start: int = 0) -> frozenset[int]: ...


class FixedProcedure:
    """One fixed tool sequence (e.g. the actions agents most often took for an intent)."""

    def __init__(self, sequence: Sequence[str]) -> None:
        self.sequence = tuple(sequence)

    def tools(self) -> frozenset[str]:
        return frozenset(self.sequence)

    def reach(self, gold: Sequence[str], start: int = 0) -> int:
        position = start
        for tool in self.sequence:
            if position < len(gold) and tool == gold[position]:
                position += 1
        return position

    def ends(self, gold: Sequence[str], start: int = 0) -> frozenset[int]:
        end = start + len(self.sequence)
        return frozenset({end}) if tuple(gold[start:end]) == self.sequence else frozenset()


def ordered_prefix(routed: Sequence[Iterable[Procedure]], gold: Sequence[str]) -> int:
    """The longest prefix of ``gold`` reproduced by chaining one walk per request, in order.
    ``routed``: the candidate skills of every request (one skill; all skills for oracle routing).
    Keeping only the best position per request is exact because ``reach`` is monotone."""
    position = 0
    for candidates in routed:
        position = max((graph.reach(gold, position) for graph in candidates), default=position)
    return position


def exact_chain(routed: Sequence[Iterable[Procedure]], gold: Sequence[str]) -> bool:
    """True if one walk per request (of one of its candidate skills), chained in order, produces
    exactly ``gold``."""
    positions = {0}
    for candidates in routed:
        positions = {q for p in positions for g in candidates for q in g.ends(gold, p)}
        if not positions:
            return False
    return len(gold) in positions


class GoldTask(Frozen):
    task_id: str
    requests: Annotated[tuple[str, ...], Field(min_length=1)]
    """The task's ticket split into its requests, in order."""
    writes: tuple[str, ...]
    """Gold state-changing tool calls and hand-overs, in order."""
    reads: tuple[str, ...]
    """Gold look-ups."""


class TaskMatch(Frozen):
    task_id: str
    routed: tuple[str, ...]
    """The skill each request was routed to."""
    writes: tuple[str, ...]
    ordered: int
    """Gold writes reproduced in order (prefix length)."""
    write_recall: float
    read_recall: float
    oracle_ordered: int
    """The same with the best skill of the library for every request."""
    exact: bool = False
    """Some walk of the routed skills produces exactly the gold sequence (``exact_chain``)."""
    oracle_exact: bool = False

    @property
    def complete(self) -> bool:
        return self.ordered == len(self.writes)


def _recall(gold: Sequence[str], available: frozenset[str]) -> float:
    return sum(tool in available for tool in gold) / len(gold) if gold else 1.0


def match_task(task: GoldTask, routed: Sequence[str], graphs: Mapping[str, Procedure]) -> TaskMatch:
    """Score one task whose requests were routed to ``routed`` (one skill id per request);
    ``graphs``: every skill of the library, by id."""
    if len(routed) != len(task.requests):
        raise ValueError(f"task {task.task_id}: one routed skill per request required")
    chosen = [graphs[skill] for skill in routed]
    tools = frozenset(tool for graph in chosen for tool in graph.tools())
    every = list(graphs.values())
    return TaskMatch(
        task_id=task.task_id,
        routed=tuple(routed),
        writes=task.writes,
        ordered=ordered_prefix([[graph] for graph in chosen], task.writes),
        write_recall=round(_recall(task.writes, tools), 4),
        read_recall=round(_recall(task.reads, tools), 4),
        oracle_ordered=ordered_prefix([every] * len(task.requests), task.writes),
        exact=exact_chain([[graph] for graph in chosen], task.writes),
        oracle_exact=exact_chain([every] * len(task.requests), task.writes),
    )


class ProcedureScores(Frozen):
    tasks: int
    with_writes: int
    complete: float
    """Share of tasks with writes whose gold writes are all reproduced in order."""
    ordered: float
    """Mean share of gold writes reproduced in order (tasks with writes)."""
    write_recall: float
    read_recall: float
    oracle_complete: float
    oracle_ordered: float
    exact: float = 0.0
    """Share of tasks with writes whose routed skills produce exactly the gold sequence."""
    oracle_exact: float = 0.0


def _mean(values: Iterable[float]) -> float:
    collected = list(values)
    return round(sum(collected) / len(collected), 4) if collected else 0.0


def summarise(matches: Sequence[TaskMatch]) -> ProcedureScores:
    scored = [m for m in matches if m.writes]
    return ProcedureScores(
        tasks=len(matches),
        with_writes=len(scored),
        complete=_mean(float(m.complete) for m in scored),
        ordered=_mean(m.ordered / len(m.writes) for m in scored),
        write_recall=_mean(m.write_recall for m in scored),
        read_recall=_mean(m.read_recall for m in matches),
        oracle_complete=_mean(float(m.oracle_ordered == len(m.writes)) for m in scored),
        oracle_ordered=_mean(m.oracle_ordered / len(m.writes) for m in scored),
        exact=_mean(float(m.exact) for m in scored),
        oracle_exact=_mean(float(m.oracle_exact) for m in scored),
    )
