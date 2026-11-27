"""Rewrite a τ-bench skill library as lean skills (see ``application/induction/lean.py``).

    python -m sslcs.tau_lean --library runs/tau/retail-policy-v3 --out runs/tau/retail-lean \\
        --with-policy

The teacher rewrites each active skill, from the skill and its evidence tickets, into at most
``--max-steps`` short steps with explicit pitfalls; ``--with-policy`` also shows it the domain's
written policy. A skill whose rewrite stays invalid keeps its original form. The output directory
is a complete library for ``sslcs.tau_run``; skills already rewritten are kept on a rerun.
"""

import argparse
import json
import shutil
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

from sslcs.adapters.bench import tau
from sslcs.adapters.skill_yaml import read_skill, write_skill
from sslcs.application.induction.lean import LEAN_NOTE, MAX_CHARS, MAX_STEPS, lean_skill
from sslcs.application.repair import RepairFailedError
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.render import to_markdown, to_prompt
from sslcs.domain.skill import Skill
from sslcs.domain.tools import ToolCatalog
from sslcs.tau_run import exemplars
from sslcs.wiring import build_teacher

COPIED = ("catalog.json", "induction.json")
"""What a library needs besides its skills (``sslcs.tau_run.load_library``)."""


def is_lean(skill: Skill) -> bool:
    return skill.provenance.note.startswith(LEAN_NOTE)


def rewrite_library(
    source: Path,
    out: Path,
    teacher: Teacher,
    domain: tau.TauDomain,
    *,
    max_steps: int = MAX_STEPS,
    max_chars: int = MAX_CHARS,
    with_policy: bool = False,
    only: frozenset[str] | None = None,
    progress: bool = True,
) -> tuple[list[Skill], list[str]]:
    """Return (the lean skills, ids kept in their original form).

    Skills already in ``out`` are kept unless named in ``only``; with ``only``, no other skill is
    rewritten (missing ones are copied unchanged)."""
    catalog = ToolCatalog.model_validate_json((source / "catalog.json").read_text("utf-8"))
    texts = exemplars(source, domain)
    skills = [read_skill(p) for p in sorted((source / "skills").glob("*.yaml"))]
    known = frozenset(s.skill_id for s in skills if s.is_active)
    (out / "skills").mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        shutil.copyfile(source / name, out / name)
    result: list[Skill] = []
    for original in skills:
        target = out / "skills" / f"{original.skill_id}.yaml"
        chosen = only is None or original.skill_id in only
        if target.exists() and not (only is not None and chosen):
            result.append(read_skill(target))
            continue
        skill = original
        if original.is_active and chosen:
            tickets = [texts[t] for t in original.provenance.evidence if t in texts]
            try:
                skill = lean_skill(
                    teacher,
                    original,
                    tickets,
                    catalog,
                    known_skills=known,
                    max_steps=max_steps,
                    max_chars=max_chars,
                    policy=domain.policy if with_policy else None,
                )
            except RepairFailedError:
                skill = original
        write_skill(skill, target)
        (out / "skills" / f"{skill.skill_id}.md").write_text(to_markdown(skill), "utf-8")
        result.append(skill)
        if progress and chosen:
            size = len(to_prompt(skill))
            print(
                f"{skill.skill_id}: {len(original.steps())} -> {len(skill.steps())} steps, "
                f"{size} characters{'' if is_lean(skill) else ' (kept: rewrite stayed invalid)'}",
                flush=True,
            )
    kept = [str(s.skill_id) for s in result if s.is_active and not is_lean(s)]
    return result, kept


def summary(
    source: Path, before: Sequence[Skill], after: Sequence[Skill], kept: Sequence[str], cost: float
) -> str:
    def median_steps(skills: Sequence[Skill]) -> float:
        return statistics.median(len(s.steps()) for s in skills if s.is_active)

    lines = [
        f"# Lean library from `{source}`",
        "",
        f"- skills: {len(after)}; median steps {median_steps(before)} -> {median_steps(after)}",
        f"- kept in their original form (rewrite stayed invalid): {', '.join(kept) or 'none'}",
        f"- teacher cost of this session: ${cost:.2f}",
        "",
        "| skill | steps before | steps after | pitfalls |",
        "|---|---|---|---|",
    ]
    old = {s.skill_id: s for s in before}
    for skill in after:
        lines.append(
            f"| `{skill.skill_id}` | {len(old[skill.skill_id].steps())} | {len(skill.steps())} | "
            f"{len(skill.policy.pitfalls)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.tau_lean", description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domain", default="retail")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS)
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated skill ids to (re)write; the others are left as they are",
    )
    parser.add_argument(
        "--with-policy",
        action="store_true",
        help="show the teacher the domain's written policy (when the agent will have it too)",
    )
    args = parser.parse_args(argv)
    settings = Settings()
    teacher = build_teacher(settings)
    source: Path = args.library
    out: Path = args.out
    before = [read_skill(p) for p in sorted((source / "skills").glob("*.yaml"))]
    after, kept = rewrite_library(
        source,
        out,
        teacher,
        tau.load_domain(args.domain),
        max_steps=args.max_steps,
        max_chars=args.max_chars,
        with_policy=args.with_policy,
        only=frozenset(args.only.split(",")) if args.only else None,
    )
    config = {
        "source": str(source),
        "lean_max_steps": args.max_steps,
        "lean_max_chars": args.max_chars,
        "with_policy": args.with_policy,
        "kept_original": kept,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2), "utf-8")
    text = summary(source, before, after, kept, teacher.meter.cost_usd)
    (out / "summary.md").write_text(text, "utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
