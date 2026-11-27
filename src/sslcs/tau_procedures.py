"""Check τ-bench skill libraries against the tasks' gold actions, without execution.

    python -m sslcs.tau_procedures --library runs/tau/retail-tickets-v3 runs/tau/retail-policy-v3 \\
        [--split test] [--name test-v3]

Every task's ticket is split into its requests by the teacher (the induction's own step, cached),
each request is routed by the v2 embedding stage over a library's skills, and the skills reached
are checked against the task's gold actions (``sslcs.eval.procedure_match``): gold writes
reproduced in order, write and look-up recall, and the same with oracle routing. Results go to
``runs/tau-procedures/<name>/`` (``result.json``, ``summary.md``).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from sslcs.adapters.bench import tau
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.induction.pipeline import InductionConfig
from sslcs.application.induction.steps import PARENT, split_requests
from sslcs.application.routing_setup import make_router
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolKind
from sslcs.eval.naming import TEST_NOTE
from sslcs.eval.procedure_match import (
    GoldTask,
    ProcedureScores,
    SkillGraph,
    TaskMatch,
    match_task,
    summarise,
)
from sslcs.routing_setups import V2_EMBED
from sslcs.tau_run import load_library
from sslcs.wiring import build_route_embedder, build_teacher


class LibraryCheck(Frozen):
    library: str
    skills: int
    scores: ProcedureScores
    tasks: tuple[TaskMatch, ...]


class ProcedureCheck(Frozen):
    name: str
    domain: str
    split: str
    setup: str
    tasks: int
    requests: int
    teacher_cost_usd: float
    """What splitting the tickets cost (made now or replayed from the cache)."""
    libraries: tuple[LibraryCheck, ...]


def gold_tasks_with_requests(
    tasks: Sequence[tau.TauGoldTask],
    requests: Sequence[Ticket],
    writes: frozenset[str],
    reads: frozenset[str],
) -> list[GoldTask]:
    """Each task with its requests (in order) and its gold writes and look-ups."""
    by_ticket: dict[str, list[str]] = {}
    for request in requests:
        parent = request.metadata.get(PARENT, request.ticket_id)
        by_ticket.setdefault(parent, []).append(request.text)
    return [
        GoldTask(
            task_id=task.task_id,
            requests=tuple(by_ticket[task.ticket.ticket_id]),
            writes=tuple(a for a in task.actions if a in writes),
            reads=tuple(a for a in task.actions if a in reads),
        )
        for task in tasks
    ]


def check_library(
    library: Path, domain: tau.TauDomain, tasks: Sequence[GoldTask], embedder: CachingEmbedder
) -> LibraryCheck:
    loaded = load_library(library, domain)
    router = make_router(V2_EMBED, loaded.skills, embedder, exemplars=loaded.texts)
    graphs = {str(s.skill_id): SkillGraph(s, handoff=tau.HANDOFF_TOOL) for s in loaded.skills}
    matches: list[TaskMatch] = []
    for task in tasks:
        routes = router.route(
            [
                Ticket(ticket_id=TicketId(f"{task.task_id}#q{k}"), text=text)
                for k, text in enumerate(task.requests, start=1)
            ]
        )
        routed = [r.top.unit_id if r.top is not None else "" for r in routes]
        matches.append(match_task(task, routed, graphs))
    return LibraryCheck(
        library=library.name, skills=len(graphs), scores=summarise(matches), tasks=tuple(matches)
    )


def summary(check: ProcedureCheck) -> str:
    lines = [
        f"# Procedure check `{check.name}`",
        "",
        f"- {check.domain}, {check.split} split: {check.tasks} tasks, {check.requests} requests "
        f"(tickets split by the teacher; ${check.teacher_cost_usd:.2f}); routing `{check.setup}`, "
        "top-1 per request; no execution",
        "- *complete*: every gold write (state change or hand-over) reproduced in order by the "
        "routed skills; *ordered*: mean share of gold writes reproduced in order; *oracle*: the "
        "best skill of the library for every request. Tasks without gold writes count only for "
        "look-up recall.",
        "",
        "| library | skills | complete | ordered | write recall | look-up recall | oracle complete "
        "| oracle ordered |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lib in check.libraries:
        s = lib.scores
        lines.append(
            f"| `{lib.library}` | {lib.skills} | {s.complete:.3f} | {s.ordered:.3f} | "
            f"{s.write_recall:.3f} | {s.read_recall:.3f} | {s.oracle_complete:.3f} | "
            f"{s.oracle_ordered:.3f} |"
        )
    for lib in check.libraries:
        missed = [m for m in lib.tasks if m.writes and not m.complete]
        lines += ["", f"## `{lib.library}`: {len(missed)} incomplete tasks", ""]
        lines += [
            f"- task {m.task_id}: gold {' > '.join(m.writes)}; routed {', '.join(m.routed)}; "
            f"{m.ordered}/{len(m.writes)} in order (oracle {m.oracle_ordered})"
            for m in missed
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.tau_procedures", description=__doc__)
    parser.add_argument("--library", type=Path, nargs="+", required=True)
    parser.add_argument("--domain", default="retail")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--name", default=None, help="default: <domain>-<split>")
    args = parser.parse_args(argv)
    settings = Settings()
    if args.split == "test":
        print(TEST_NOTE, flush=True)
    domain = tau.load_domain(args.domain)
    gold = tau.gold_tasks(args.domain, args.split)
    teacher = build_teacher(settings)
    requests = split_requests(
        teacher,
        [t.ticket for t in gold],
        batch_size=InductionConfig().split_batch_size,
    )
    kinds = {t.name: t.kind for t in domain.catalog.tools}
    writes = frozenset(n for n, k in kinds.items() if k is ToolKind.WRITE) | {tau.HANDOFF_TOOL}
    reads = frozenset(n for n, k in kinds.items() if k is ToolKind.READ)
    tasks = gold_tasks_with_requests(gold, requests, writes, reads)
    embedder = CachingEmbedder(build_route_embedder(V2_EMBED))
    cost = sum(t.total_usage.cost_usd or 0.0 for t in teacher.meter.summary().values())
    check = ProcedureCheck(
        name=args.name or f"{args.domain}-{args.split}",
        domain=args.domain,
        split=args.split,
        setup=V2_EMBED.name,
        tasks=len(tasks),
        requests=len(requests),
        teacher_cost_usd=round(cost, 4),
        libraries=tuple(check_library(path, domain, tasks, embedder) for path in args.library),
    )
    directory = settings.runs_dir / "tau-procedures" / check.name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(check.model_dump_json(indent=2), "utf-8")
    text = summary(check)
    (directory / "summary.md").write_text(text, "utf-8")
    print(text)
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
