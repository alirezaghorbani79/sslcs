"""Place customer messages into the skills of a guidelines-only run.

    python -m sslcs.place --base abcd-guidelines-n200-s0 [--messages real|imagined] [--name NAME]

Starting from a guidelines-only run (``--catalog --policy --imagine N``), with that run's teacher:

1. each message that one skill's procedure resolves becomes that skill's evidence (a routing
   text); no skill is rewritten;
2. messages no skill resolves are grouped into new skills, written with the guidelines and catalog;
3. messages that are not support requests stay unassigned.

``--messages real`` places the N build messages the other inputs read at the base run's size and
seed; ``--messages imagined`` places N further requests imagined from the guidelines instead.

The result is a new run, ``runs/induction/<name>`` (by default the base name with ``guidelines``
replaced by ``place-<messages>``), with ``placement.json`` recording where every message went.
Check it with ``python -m sslcs.procedures``.
"""

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal

from sslcs.adapters.datasets import registry
from sslcs.adapters.skill_yaml import write_skill
from sslcs.application.budget import TaskUsage
from sslcs.application.induction.steps import (
    attach_evidence,
    imagine_requests,
    place_messages,
)
from sslcs.application.induction.steps import write_skill as write_new_skill
from sslcs.application.repair import RepairFailedError
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.render import to_markdown
from sslcs.domain.skill import Skill
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.data import tickets
from sslcs.induce import InductionReport, RunConfig, choose_tickets
from sslcs.reroute import is_run, load_library
from sslcs.wiring import build_teacher

type Messages = Literal["real", "imagined"]

EXTRA_SET: Final = 100
"""The imagined control asks for independent set ``seed + EXTRA_SET`` (the base used ``seed``)."""
EXTRA_PREFIX: Final = "extra-imagined-"
USAGE_PREFIX: Final = "placement/"
"""Teacher usage of this command, kept apart from the base run's in ``induction.json``."""


class PlacementReport(Frozen):
    base_run: str
    messages: Messages
    n: int
    placed: dict[str, tuple[TicketId, ...]]
    """Skill id -> the messages placed into it (base skills only)."""
    new_skills: dict[str, tuple[TicketId, ...]]
    """New skill id -> the messages it was written from."""
    failed: dict[str, tuple[TicketId, ...]]
    """New groups whose skill stayed invalid after the repairs."""
    unassigned: tuple[TicketId, ...]
    teacher_cost_usd: float


def default_name(base: str, messages: Messages) -> str:
    if "guidelines" not in base:
        raise ValueError(f"cannot derive a name from {base!r}: pass --name")
    return base.replace("guidelines", f"place-{messages}", 1)


def base_config(directory: Path) -> RunConfig:
    if not is_run(directory):
        raise ValueError(f"{directory} is not an induction run")
    config = RunConfig.model_validate_json((directory / "config.json").read_text("utf-8"))
    if not (config.imagined and config.policy and config.fixed_catalog):
        raise ValueError(
            f"{directory.name} is not a guidelines-only run (--catalog --policy --imagine N)"
        )
    return config


def _usage(base: dict[str, TaskUsage], new: dict[str, TaskUsage]) -> dict[str, TaskUsage]:
    return {**base, **{f"{USAGE_PREFIX}{task}": usage for task, usage in new.items()}}


def place(
    *,
    base_dir: Path,
    out_dir: Path,
    messages: Messages,
    settings: Settings,
) -> PlacementReport:
    config = base_config(base_dir)
    report = InductionReport.model_validate_json((base_dir / "induction.json").read_text("utf-8"))
    catalog = ToolCatalog.model_validate_json((base_dir / "catalog.json").read_text("utf-8"))
    guidelines = registry.policy(
        config.dataset,
        settings,
        holdout=config.guidelines_holdout,
        seed=config.seed,
        corrupt=config.guidelines_corrupt,
    )
    teacher = build_teacher(settings.model_copy(update={"teacher_model": config.teacher_model}))

    if messages == "real":
        corpus = registry.load(config.dataset, settings)
        initial, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
        chosen = tickets(initial)
        extra: list[Ticket] = []
    else:
        imagined = imagine_requests(
            teacher, guidelines, catalog, config.n, seed=config.seed + EXTRA_SET
        )
        extra = [
            t.model_copy(update={"ticket_id": TicketId(f"{EXTRA_PREFIX}{k:03d}")})
            for k, t in enumerate(imagined, start=1)
        ]
        chosen = extra

    skills: dict[str, Skill] = {s.skill_id: s for s in load_library(base_dir).active()}
    known = [(sid, s.name, s.scheduling.goal) for sid, s in skills.items()]
    inventory = place_messages(teacher, chosen, known)
    for skill_id, members in inventory.existing:
        skills[skill_id] = attach_evidence(skills[skill_id], members)

    others = [(sid, s.scheduling.goal) for sid, s in skills.items()]
    others += [(g.spec.skill_id, g.spec.description) for g in inventory.groups]
    new_skills: dict[str, tuple[TicketId, ...]] = {}
    failed: dict[str, tuple[TicketId, ...]] = {}
    for group in inventory.groups:
        ids = tuple(t.ticket_id for t in group.tickets)
        try:
            skill = write_new_skill(
                teacher,
                group,
                catalog,
                others,
                policy=guidelines,
                real_backend=config.induction.backend_guidance,
            )
        except RepairFailedError:
            failed[group.spec.skill_id] = ids
            continue
        skills[skill.skill_id] = skill
        new_skills[skill.skill_id] = ids

    usage = teacher.meter.summary()
    cost = sum(u.total_usage.cost_usd or 0.0 for u in usage.values())
    placement = PlacementReport(
        base_run=base_dir.name,
        messages=messages,
        n=len(chosen),
        placed={sid: tuple(t.ticket_id for t in members) for sid, members in inventory.existing},
        new_skills=new_skills,
        failed=failed,
        unassigned=tuple(t.ticket_id for t in inventory.unassigned),
        teacher_cost_usd=round(cost, 4),
    )
    library = SkillLibrary(skills=tuple(skills.values()))
    _write(
        out_dir,
        base_dir=base_dir,
        config=config,
        report=report,
        library=library,
        chosen=chosen,
        extra=extra,
        usage=usage,
        placement=placement,
    )
    return placement


def _write(
    out_dir: Path,
    *,
    base_dir: Path,
    config: RunConfig,
    report: InductionReport,
    library: SkillLibrary,
    chosen: Sequence[Ticket],
    extra: Sequence[Ticket],
    usage: dict[str, TaskUsage],
    placement: PlacementReport,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    skills_dir = out_dir / "skills"
    skills_dir.mkdir(parents=True)
    run_config = config.model_copy(
        update={"name": out_dir.name, "placed": placement.messages, "base_run": base_dir.name}
    )
    (out_dir / "config.json").write_text(run_config.model_dump_json(indent=2), "utf-8")
    shutil.copyfile(base_dir / "catalog.json", out_dir / "catalog.json")
    for skill in library.skills:
        write_skill(skill, skills_dir / f"{skill.skill_id}.yaml")
        (skills_dir / f"{skill.skill_id}.md").write_text(to_markdown(skill), encoding="utf-8")
    induction = InductionReport(
        rounds=report.rounds,
        used_tickets=(*report.used_tickets, *(t.ticket_id for t in chosen)),
        teacher_usage=_usage(report.teacher_usage, usage),
        library_issues=tuple(library.issues()),
        requests=(*report.requests, *extra),
    )
    (out_dir / "induction.json").write_text(induction.model_dump_json(indent=2), "utf-8")
    (out_dir / "placement.json").write_text(placement.model_dump_json(indent=2), "utf-8")
    (out_dir / "summary.md").write_text(summary(run_config, report, placement), "utf-8")


def summary(config: RunConfig, base: InductionReport, placement: PlacementReport) -> str:
    base_cost = sum(u.total_usage.cost_usd or 0.0 for u in base.teacher_usage.values())
    placed = sum(len(ids) for ids in placement.placed.values())
    written = sum(len(ids) for ids in placement.new_skills.values())
    lost = sum(len(ids) for ids in placement.failed.values())
    lines = [
        f"# Placement run `{config.name}`",
        "",
        f"- base: `{placement.base_run}` (skills written from the guidelines for "
        f"{config.imagined} imagined requests); teacher {config.teacher_model}",
        f"- placed: {placement.n} {placement.messages} messages: {placed} into "
        f"{len(placement.placed)} existing skills; {written} found {len(placement.new_skills)} "
        f"new skills; {lost} in {len(placement.failed)} groups whose skill failed; "
        f"{len(placement.unassigned)} unassigned",
        f"- cost of producing this library ${base_cost + placement.teacher_cost_usd:.2f} "
        f"(base ${base_cost:.2f}, placement ${placement.teacher_cost_usd:.2f})",
        "- coverage needs labelled evidence and is not defined here: use "
        "`python -m sslcs.procedures`.",
        "",
        "| skill | messages placed |",
        "|---|---|",
    ]
    lines += [f"| `{sid}` | {len(ids)} |" for sid, ids in sorted(placement.placed.items())]
    lines += [
        f"| `{sid}` (new) | {len(ids)} |" for sid, ids in sorted(placement.new_skills.items())
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.place", description=__doc__)
    parser.add_argument("--base", required=True, help="a guidelines-only run in runs/induction")
    parser.add_argument("--messages", choices=("real", "imagined"), default="real")
    parser.add_argument("--name", help="the new run's name (default: derived from --base)")
    parser.add_argument("--force", action="store_true", help="redo a finished run")
    args = parser.parse_args(argv)
    settings = Settings()
    runs = settings.runs_dir / "induction"
    name = args.name or default_name(args.base, args.messages)
    out_dir = runs / name
    if (out_dir / "placement.json").exists() and not args.force:
        print(f"{name}: done already (--force to redo)")
        return 0
    result = place(
        base_dir=runs / args.base, out_dir=out_dir, messages=args.messages, settings=settings
    )
    print((out_dir / "summary.md").read_text("utf-8"), end="")
    print(f"run saved to {out_dir} (teacher ${result.teacher_cost_usd:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
