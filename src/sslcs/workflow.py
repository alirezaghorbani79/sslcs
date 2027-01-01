"""Workflow discovery on ABCD, scored by action-only exact match.

    python -m sslcs.workflow --run abcdo-guided-repair-xrepair-n200-s0 [--mode skills]
        [--split dev|test] [--reader claude-sonnet-5] [--limit N] [--workers 4] [--force]

Workflow discovery (El Hattami et al., 2023) reads a finished conversation with the agent's action
turns removed and predicts the agent's actions in order; a conversation counts only if the
predicted sequence equals the gold one. Use runs of ``abcd-official``, whose libraries never saw an
official test conversation.

``--mode skills``: a reader model sees the run's skills, each as a numbered list of its action
paths (``SkillGraph.walks``), and chooses one path. ``--mode guidelines``: the reader gets the
written guidelines and tool catalog and lists the actions itself. ``hybrid`` adds the skills'
paths to that, ``counts`` the paths with their build-split frequencies, and ``examples`` the paths
and similar recorded build conversations. ``ceiling`` is the share of conversations whose gold
sequence is a listed path (skills mode).

Results: ``runs/workflow/<run>-<mode>[@test]/result.json`` and ``summary.md``.
"""

import argparse
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Literal

import numpy as np

from sslcs.adapters.datasets import registry
from sslcs.application.teacher import Teacher, TeacherOutputError
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.skill import Skill
from sslcs.eval.data import LabeledTicket
from sslcs.eval.naming import EVAL_SPLITS, EvalSplit
from sslcs.eval.procedure_match import SkillGraph
from sslcs.induce import RunConfig
from sslcs.ports.embedder import Embedder, Vectors
from sslcs.ports.llm import TeacherCallError, TeacherRequest
from sslcs.procedures import HANDOFF
from sslcs.reroute import is_run, load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.wiring import LOCAL_TEACHER_PREFIX, build_route_embedder, build_teacher

type Mode = Literal["skills", "guidelines", "hybrid", "examples", "counts"]
ACTION_PREFIX: Final = "[action]:"
SKILLS_SYSTEM: Final = """You read a finished customer-service conversation between a customer and \
an agent of an online clothing store. The agent clicked buttons in the company's system during the \
conversation (looking up accounts, verifying identity, issuing refunds, and so on); those clicks \
were removed from the transcript. Below are the company's procedures, each with numbered paths: a \
path is the exact sequence of buttons an agent clicks when the procedure goes that way. Choose the \
one path whose buttons the agent clicked in this conversation, in order, with no button missing or \
added. Answer with its id."""
CONDITIONS_NOTE: Final = """A path may end with its conditions in brackets: the branch \
conditions the procedure checks, in order, to go that way; "or" separates alternative ways to \
reach the same path (exists($x): the value x is known; nl("..."): a judgement about the \
conversation; otherwise: none of that step's earlier branches applied). Use them to tell apart \
paths of the same procedure."""
GUIDELINES_SYSTEM: Final = """You read a finished customer-service conversation between a \
customer and an agent of an online clothing store. The agent clicked buttons in the company's \
system during the conversation (looking up accounts, verifying identity, issuing refunds, and so \
on); those clicks were removed from the transcript. Using the company's guidelines and its list of \
buttons below, list the buttons the agent clicked in this conversation, in order, each by its \
exact name."""

HYBRID_NOTE: Final = """The company's procedures below were written from these guidelines and \
checked against what its agents did; each lists the paths agents take. Use them as a guide: agents \
usually follow one of these paths, but list what this agent did."""
COUNTS_NOTE: Final = """After each path, the number of recorded conversations of the company \
in which agents clicked exactly that sequence shows how often agents take it."""
EXAMPLES_NOTE: Final = """Recorded conversations of the company's agents that resemble this one \
follow, each with the buttons its agent clicked; agents handle similar requests in similar ways."""
EXAMPLES: Final = 5
"""Recorded build conversations shown per conversation in the ``examples`` mode."""
RETRIES: Final = 4
RETRY_WAIT: Final = 20.0
"""Seconds before the first retry of a failed reader call (then twice, three times as long)."""


class PathChoice(Frozen):
    path: str
    """The id of the chosen path, e.g. ``P3.2``."""


class ActionList(Frozen):
    actions: tuple[str, ...]


class WorkflowTask(Frozen):
    task_id: str
    gold: tuple[str, ...]
    predicted: tuple[str, ...]
    exact: bool
    listed: bool
    """The gold sequence is one of the paths shown (always False for the guidelines mode)."""


class WorkflowResult(Frozen):
    run: str
    mode: Mode
    split: EvalSplit
    reader: str
    tickets: int
    exact: float
    """Action-only exact match: the share of conversations predicted exactly."""
    ceiling: float
    paths: int
    teacher_cost_usd: float
    tasks: tuple[WorkflowTask, ...]


def without_actions(dialogue: str) -> str:
    """The transcript with the agent's action turns removed, as workflow discovery reads it."""
    return "\n".join(line for line in dialogue.splitlines() if not line.startswith(ACTION_PREFIX))


def path_table(skills: Sequence[Skill]) -> dict[str, tuple[str, ...]]:
    """Path id (``P<skill>.<path>``, 1-based) -> its action sequence, skills in id order."""
    table: dict[str, tuple[str, ...]] = {}
    ordered = sorted(skills, key=lambda s: str(s.skill_id))
    for i, skill in enumerate(ordered, 1):
        for j, walk in enumerate(SkillGraph(skill, handoff=HANDOFF).walks(), 1):
            table[f"P{i}.{j}"] = walk
    return table


def condition_table(skills: Sequence[Skill]) -> dict[str, tuple[tuple[str, ...], ...]]:
    """Path id (as in ``path_table``) -> the alternative sets of branch conditions of that path."""
    table: dict[str, tuple[tuple[str, ...], ...]] = {}
    ordered = sorted(skills, key=lambda s: str(s.skill_id))
    for i, skill in enumerate(ordered, 1):
        conditions = SkillGraph(skill, handoff=HANDOFF).walk_conditions()
        for j, walk in enumerate(conditions, 1):
            table[f"P{i}.{j}"] = conditions[walk]
    return table


def _conditions_text(alternatives: Sequence[tuple[str, ...]]) -> str:
    """``  [if a; b]``, or ``  [if (a; b) or (c)]`` for several alternatives; empty if some walk
    to the path needs no condition."""
    sets = [s for s in alternatives if s]
    if not sets or len(sets) < len(alternatives):  # some walk needs no condition at all
        return ""
    if len(sets) == 1:
        return f"  [if {'; '.join(sets[0])}]"
    return "  [if " + " or ".join(f"({'; '.join(s)})" for s in sets) + "]"


def procedures_text(
    skills: Sequence[Skill],
    table: dict[str, tuple[str, ...]],
    counts: Mapping[tuple[str, ...], int] | None = None,
    conditions: Mapping[str, tuple[tuple[str, ...], ...]] | None = None,
) -> str:
    """The skills with their numbered paths; with ``counts``, how many recorded conversations
    followed each path exactly; with ``conditions``, the branch conditions of each path."""
    ordered = sorted(skills, key=lambda s: str(s.skill_id))
    blocks: list[str] = []
    for i, skill in enumerate(ordered, 1):
        lines = [f"Procedure {i}: {skill.name}. {skill.scheduling.goal}"]
        for pid, walk in table.items():
            if pid.startswith(f"P{i}."):
                text = " -> ".join(walk) if walk else "(no button)"
                if counts is not None:
                    text += f"  (agents: {counts.get(walk, 0)})"
                if conditions is not None:
                    text += _conditions_text(conditions.get(pid, ()))
                lines.append(f"  {pid}: {text}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _parallel[T](jobs: Sequence[Callable[[], T]], workers: int) -> list[T]:
    def call(job: Callable[[], T]) -> T:
        return job()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(call, jobs))


class Examples:
    """The recorded build conversations most similar to a conversation (cosine similarity of the
    transcripts without actions), with the actions their agents took."""

    def __init__(self, pool: Sequence[LabeledTicket], embedder: Embedder, k: int = EXAMPLES):
        self.pool = [item for item in pool if item.actions]
        self.embedder = embedder
        self.k = k
        self.vectors = self._unit(
            embedder.embed_documents([without_actions(i.dialogue) for i in self.pool])
        )

    @staticmethod
    def _unit(vectors: Vectors) -> Vectors:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)

    def nearest(self, items: Sequence[LabeledTicket]) -> list[str]:
        """For each item, its examples as prompt text (most similar last)."""
        queries = self._unit(
            self.embedder.embed_queries([without_actions(i.dialogue) for i in items])
        )
        texts: list[str] = []
        for row in queries @ self.vectors.T:
            chosen = [int(i) for i in np.argsort(-row)[: self.k][::-1]]
            blocks = [
                f"Example {n}:\n{without_actions(self.pool[i].dialogue)}\n"
                f"Buttons clicked: {' -> '.join(self.pool[i].actions)}"
                for n, i in enumerate(chosen, 1)
            ]
            texts.append("\n\n".join(blocks))
        return texts


class Reader:
    """Predicts one conversation's actions, by choosing a path or by listing actions."""

    def __init__(
        self, teacher: Teacher, mode: Mode, system: str, table: dict[str, tuple[str, ...]]
    ):
        self.teacher = teacher
        self.mode = mode
        self.system = system
        self.table = table

    def predict(self, item: LabeledTicket, examples: str = "") -> tuple[str, ...]:
        prompt = f"Conversation:\n{without_actions(item.dialogue)}"
        if examples:
            prompt = f"{EXAMPLES_NOTE}\n\n{examples}\n\nThe conversation to read:\n{prompt}"
        request = TeacherRequest(task=f"workflow_{self.mode}", system=self.system, prompt=prompt)
        for attempt in range(RETRIES):
            try:
                if self.mode == "skills":
                    choice = self.teacher.generate(request, PathChoice).value
                    return self.table.get(choice.path.strip(), ())
                return self.teacher.generate(request, ActionList).value.actions
            except TeacherOutputError:
                return ()
            except TeacherCallError:  # a dropped connection or a busy service: wait and retry
                if attempt == RETRIES - 1:
                    raise
                time.sleep(RETRY_WAIT * (attempt + 1))
        raise AssertionError("unreachable")


def evaluate(
    run_dir: Path,
    *,
    mode: Mode,
    split: EvalSplit,
    settings: Settings,
    reader: str,
    limit: int | None = None,
    workers: int = 4,
    conditions: bool = False,
) -> WorkflowResult:
    if not is_run(run_dir):
        raise ValueError(f"{run_dir} is not an induction run")
    config = RunConfig.model_validate_json((run_dir / "config.json").read_text("utf-8"))
    corpus = registry.load(config.dataset, settings)
    evaluation = list(corpus.splits.test if split == "test" else corpus.splits.dev)
    evaluation = [item for item in evaluation if item.actions][:limit]
    if not evaluation:
        raise ValueError(f"{config.dataset} records no agent actions")
    skills = list(load_library(run_dir).active())
    table = path_table(skills)
    if mode == "skills" and conditions:
        listed = procedures_text(skills, table, conditions=condition_table(skills))
        system = f"{SKILLS_SYSTEM} {CONDITIONS_NOTE}\n\n{listed}"
    elif mode == "skills":
        system = f"{SKILLS_SYSTEM}\n\n{procedures_text(skills, table)}"
    else:
        catalog = registry.tool_catalog(config.dataset, settings)
        buttons = "\n".join(f"- {tool.name}: {tool.description}" for tool in catalog.tools)
        policy = registry.policy(config.dataset, settings)
        system = f"{GUIDELINES_SYSTEM}\n\nButtons:\n{buttons}\n\nGuidelines:\n{policy}"
        if mode == "counts":
            counts = Counter(item.actions for item in corpus.splits.build if item.actions)
            listed = procedures_text(skills, table, counts)
            system += f"\n\n{HYBRID_NOTE} {COUNTS_NOTE}\n\n{listed}"
        elif mode != "guidelines":
            system += f"\n\n{HYBRID_NOTE}\n\n{procedures_text(skills, table)}"
    examples = [""] * len(evaluation)
    if mode == "examples":
        pool = Examples(corpus.splits.build, build_route_embedder(V2_EMBED))
        examples = pool.nearest(evaluation)
    teacher = build_teacher(settings.model_copy(update={"teacher_model": reader}))
    model = Reader(teacher, mode, system, table)

    def job(item: LabeledTicket, shown: str) -> Callable[[], tuple[str, ...]]:
        return lambda: model.predict(item, shown)

    predicted = _parallel(
        [job(item, shown) for item, shown in zip(evaluation, examples, strict=True)], workers
    )
    listed_paths = set(table.values()) if mode == "skills" else set[tuple[str, ...]]()
    tasks = tuple(
        WorkflowTask(
            task_id=str(item.ticket.ticket_id),
            gold=item.actions,
            predicted=guess,
            exact=guess == item.actions,
            listed=item.actions in listed_paths,
        )
        for item, guess in zip(evaluation, predicted, strict=True)
    )
    cost = sum(u.total_usage.cost_usd or 0.0 for u in teacher.meter.summary().values())
    return WorkflowResult(
        run=run_dir.name,
        mode=mode,
        split=split,
        reader=reader,
        tickets=len(tasks),
        exact=sum(t.exact for t in tasks) / len(tasks),
        ceiling=sum(t.listed for t in tasks) / len(tasks),
        paths=len(table),
        teacher_cost_usd=round(cost, 4),
        tasks=tasks,
    )


def summary(result: WorkflowResult) -> str:
    lines = [
        f"# Workflow discovery: `{result.run}` ({result.mode}, {result.split})",
        "",
        f"- reader: {result.reader}; conversations: {result.tickets}",
        f"- action-only exact match: {result.exact:.3f}",
    ]
    if result.mode == "skills":
        lines.append(f"- ceiling (gold among the {result.paths} paths shown): {result.ceiling:.3f}")
    lines.append(f"- reader cost ${result.teacher_cost_usd:.2f}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.workflow", description=__doc__)
    parser.add_argument("--run", required=True, help="an induction run (runs/induction)")
    parser.add_argument(
        "--mode", choices=("skills", "guidelines", "hybrid", "examples", "counts"), default="skills"
    )
    parser.add_argument("--split", choices=EVAL_SPLITS, default="dev")
    parser.add_argument("--reader", default="claude-sonnet-5", help="the model that reads")
    parser.add_argument("--limit", type=int, help="only the first N conversations")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--conditions", action="store_true", help="show each path's branch conditions (skills mode)"
    )
    args = parser.parse_args(argv)
    settings = Settings()
    suffix = "" if args.split == "dev" else f"@{args.split}"
    limited = "" if args.limit is None else f"-{args.limit}"
    reader = args.reader.removeprefix(LOCAL_TEACHER_PREFIX)
    local = "" if reader == args.reader else "-" + reader.replace(":", "-").replace("/", "-")
    cond = "-cond" if args.conditions else ""
    out = settings.runs_dir / "workflow" / f"{args.run}-{args.mode}{cond}{limited}{local}{suffix}"
    if (out / "result.json").exists() and not args.force:
        print((out / "summary.md").read_text("utf-8"), end="")
        return 0
    result = evaluate(
        settings.runs_dir / "induction" / args.run,
        mode=args.mode,
        split=args.split,
        settings=settings,
        reader=args.reader,
        limit=args.limit,
        workers=args.workers,
        conditions=args.conditions,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(result.model_dump_json(indent=2), "utf-8")
    (out / "summary.md").write_text(summary(result), "utf-8")
    print(summary(result), end="")
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
