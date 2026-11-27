"""Induce a skill library from τ³-bench train tasks.

    python -m sslcs.tau_induce --domain retail --variant policy   # tickets + policy
    python -m sslcs.tau_induce --domain retail --variant tickets  # tickets only
    python -m sslcs.tau_induce --domain retail --split-only       # only split the tickets
    python -m sslcs.tau_induce --domain retail --variant policy-only --imagine 169

Input: one pseudo-ticket per train task (see ``adapters.bench.tau``); skills are written against
the benchmark's real tools (fixed catalog). Tickets are first split into their separate requests,
then induction runs with discovery on and no gap rounds. Test tasks are never read.

``policy-only`` reads no ticket: the teacher imagines ``--imagine`` requests from the policy and
tools, and skills are induced from those with the policy.

Results: ``runs/tau/<domain>-<variant>/`` (skills, catalog, per-round report, summary.md).
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from sslcs.adapters.bench import tau
from sslcs.adapters.skill_yaml import write_skill
from sslcs.application.induction.pipeline import (
    InductionConfig,
    InductionPipeline,
    InductionResult,
)
from sslcs.application.induction.steps import PARENT, imagine_requests, split_requests
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.render import to_markdown
from sslcs.domain.ticket import Ticket
from sslcs.induce import InductionReport
from sslcs.wiring import build_embedder, build_teacher

type Variant = Literal["policy", "tickets", "policy-only"]


class TauInduceConfig(Frozen):
    name: str
    benchmark: str = "tau2-bench 1.0.1"
    domain: str
    variant: Variant
    train_tasks: int
    """Train tickets read (0 for the policy-only control)."""
    imagined_requests: int = 0
    """Requests the teacher imagined from the policy (policy-only control)."""
    teacher_model: str
    embed_model: str
    induction: InductionConfig


def write_run(
    directory: Path,
    config: TauInduceConfig,
    result: InductionResult,
    imagined: Sequence[Ticket] = (),
) -> None:
    """``imagined``: requests the skills were induced from instead of tickets (policy-only); saved
    with the split requests so that routing finds their texts."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(config.model_dump_json(indent=2), "utf-8")
    (directory / "catalog.json").write_text(result.catalog.model_dump_json(indent=2), "utf-8")
    skills_dir = directory / "skills"
    for skill in result.library.skills:
        write_skill(skill, skills_dir / f"{skill.skill_id}.yaml")
        (skills_dir / f"{skill.skill_id}.md").write_text(to_markdown(skill), "utf-8")
    report = InductionReport(
        rounds=result.rounds,
        used_tickets=result.used_tickets,
        teacher_usage=result.teacher_usage,
        library_issues=tuple(result.library.issues()),
        requests=(*result.requests, *imagined),
    )
    (directory / "induction.json").write_text(report.model_dump_json(indent=2), "utf-8")
    (directory / "summary.md").write_text(summary(config, result), "utf-8")


def summary(config: TauInduceConfig, result: InductionResult) -> str:
    made = sum(u.calls for u in result.teacher_usage.values())
    cached = sum(u.cached_calls for u in result.teacher_usage.values())
    spent = sum(u.usage.cost_usd or 0.0 for u in result.teacher_usage.values())
    total = sum(u.total_usage.cost_usd or 0.0 for u in result.teacher_usage.values())
    (round0,) = result.rounds
    active = result.library.active()
    source = {
        "policy": "train tickets + policy document",
        "tickets": "train tickets only",
        "policy-only": f"{config.imagined_requests} requests imagined from the policy document, "
        "no ticket read",
    }[config.variant]
    lines = [
        f"# τ-bench induction `{config.name}`",
        "",
        f"- benchmark: {config.benchmark}, domain {config.domain}, variant **{config.variant}** "
        f"({source})",
        f"- train tasks read: {config.train_tasks}; test tasks read: 0",
        f"- teacher: {config.teacher_model}; calls {made + cached} ({made} new, {cached} cached); "
        f"cost of this library ${total:.2f} (spent now ${spent:.2f})",
        f"- fixed tool catalog: {len(result.catalog.tools)} tools",
        f"- groups {round0.groups}, skills created {len(round0.created)}, failed "
        f"{len(round0.failed)}, merged {sum(m.merged for m in round0.merges)}, audited out "
        f"{round0.audited_out}, new from left-overs {len(round0.leftover_groups)}, "
        f"unassigned {round0.unassigned}",
        "",
        f"## Skills ({len(active)})",
        "",
        "| skill | goal | evidence | steps | tools |",
        "|---|---|---|---|---|",
    ]
    for skill in active:
        tools = sorted({s.tool for s in skill.steps() if s.tool})
        lines.append(
            f"| `{skill.skill_id}` | {skill.scheduling.goal} | {len(skill.provenance.evidence)} "
            f"| {len(skill.steps())} | {', '.join(tools) or '-'} |"
        )
    if round0.failed:
        lines += ["", "## Failed groups", ""]
        lines += [
            f"- `{f.skill_id}` ({f.tickets} tickets): {'; '.join(f.problems)}"
            for f in round0.failed
        ]
    return "\n".join(lines) + "\n"


def split_report(tickets: Sequence[Ticket], requests: Sequence[Ticket]) -> str:
    """Every ticket with the requests it was split into (compound tickets marked)."""
    by_parent: dict[str, list[Ticket]] = {}
    for r in requests:
        by_parent.setdefault(r.metadata.get(PARENT, r.ticket_id), []).append(r)
    compound = sum(len(by_parent.get(t.ticket_id, [])) > 1 for t in tickets)
    lines = [
        f"# Request split: {len(tickets)} tickets -> {len(requests)} requests "
        f"({compound} compound tickets)",
        "",
    ]
    for t in tickets:
        parts = by_parent.get(t.ticket_id, [])
        lines.append(f"## `{t.ticket_id}`{' (compound)' if len(parts) > 1 else ''}")
        lines += ["", f"> {t.text}", ""]
        if len(parts) > 1:
            lines += [f"{k}. {r.text}" for k, r in enumerate(parts, start=1)] + [""]
    return "\n".join(lines)


def _progress(message: str) -> None:
    print(message, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.tau_induce", description=__doc__)
    parser.add_argument("--domain", default="retail")
    parser.add_argument("--variant", choices=["policy", "tickets", "policy-only"], default="policy")
    parser.add_argument(
        "--imagine",
        type=int,
        default=None,
        help="policy-only: how many requests to imagine (the train requests: 169 for retail)",
    )
    parser.add_argument("--name", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--split-only", action="store_true", help="only split the tickets into requests"
    )
    args = parser.parse_args(argv)
    variant: Variant = args.variant
    settings = Settings()
    domain = tau.load_domain(args.domain)
    induction = InductionConfig(
        gap_rounds=0,
        split_requests=True,
        audit_groups=True,
        place_leftovers=True,
        workers=args.workers,
    )
    name = args.name or f"{args.domain}-{variant}"
    if variant == "policy-only" and (args.imagine is None or args.imagine < 1):
        parser.error("--variant policy-only needs --imagine N (N >= 1)")
    tickets = [t.ticket for t in domain.train]
    if args.split_only:
        requests = split_requests(
            build_teacher(settings),
            tickets,
            max_repairs=induction.max_repairs,
            batch_size=induction.split_batch_size,
        )
        directory = settings.runs_dir / "tau" / f"{args.domain}-split"
        directory.mkdir(parents=True, exist_ok=True)
        report = split_report(tickets, requests)
        (directory / "requests.md").write_text(report, "utf-8")
        print(report.split("\n", 1)[0])
        print(f"saved to {directory / 'requests.md'}")
        return 0
    teacher = build_teacher(settings)
    imagined: list[Ticket] = []
    if variant == "policy-only":
        imagined = imagine_requests(teacher, domain.policy, domain.catalog, args.imagine)
        tickets = imagined
        induction = induction.model_copy(update={"split_requests": False})
    config = TauInduceConfig(
        name=name,
        domain=args.domain,
        variant=variant,
        train_tasks=0 if variant == "policy-only" else len(domain.train),
        imagined_requests=len(imagined),
        teacher_model=settings.teacher_model,
        embed_model=settings.embed_model,
        induction=induction,
    )
    pipeline = InductionPipeline(teacher, build_embedder(settings), induction, progress=_progress)
    result = pipeline.run(
        tickets,
        catalog=domain.catalog,
        policy=None if variant == "tickets" else domain.policy,
    )
    directory = settings.runs_dir / "tau" / name
    write_run(directory, config, result, imagined)
    if imagined:
        listing = "\n".join(f"{k}. {t.text}" for k, t in enumerate(imagined, start=1))
        (directory / "imagined.md").write_text(
            f"# Requests imagined from the policy ({len(imagined)})\n\n{listing}\n", "utf-8"
        )
    print()
    print(summary(config, result))
    print(f"saved to {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
