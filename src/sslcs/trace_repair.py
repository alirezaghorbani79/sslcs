"""Repair the skills of a saved run against recorded agent actions.

    python -m sslcs.trace_repair --run abcd-place-real-n200-s0 [--traces 1000] [--no-route-fix]
    python -m sslcs.trace_repair --run abcd-place-real-n200-s0 --mode unverified

The traces are a seeded sample of build-split conversations with the agents' recorded actions.
Modes (see ``sslcs.application.induction.trace_repair``):

* ``verified`` - traces are classified against the library; a message whose trace another skill
  reproduces becomes that skill's evidence (``--no-route-fix`` turns this off), and skills with
  supported procedure deviations are revised by the run's teacher with the guidelines, keeping a
  revision only if the check accepts it;
* ``unverified`` - the skills a verified run (``--match``) revised, each revised from as many
  randomly chosen routed traces as it was shown there, with no check and no routing fix;
  ``verified --accept-all`` is the ablation of the check alone (the same counterexamples and
  prompt, the first valid revision kept), ``verified --no-gate`` that of the policy gate;
* ``extra`` - repair steps the skills force but the agents did not take;
* ``paths`` - integrate frequent agent paths a skill cannot follow exactly.

The result is a new run (by default ``<family>-<repair|prepair|urepair|xrepair|mrepair>-n<N>-s<S>``,
the ablations ``arepair`` or ``aprepair`` and ``ngrepair``) with ``repair.json``; check it with
``python -m sslcs.procedures``.
"""

import argparse
import random
import re
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final, Literal

from pydantic import Field

from sslcs.adapters.datasets import registry
from sslcs.adapters.datasets.registry import Corpus
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.adapters.skill_yaml import write_skill
from sslcs.application.budget import TaskUsage
from sslcs.application.induction.trace_repair import (
    DeviationGroup,
    Kind,
    RepairOutcome,
    Trace,
    Verdict,
    blind_repair,
    classify,
    exactly,
    extra_groups,
    graphs_of,
    opened_skips,
    path_groups,
    repair_skill,
    supported_groups,
)
from sslcs.application.routing_setup import RoutingSetup, make_router
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.domain.render import to_markdown
from sslcs.domain.skill import Skill
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.splits import sample
from sslcs.induce import InductionReport, RunConfig
from sslcs.procedures import EMBEDDING_SETUPS, run_texts
from sslcs.reroute import is_run, load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.wiring import build_route_embedder, build_teacher

type Mode = Literal["verified", "unverified", "extra", "paths"]

TRACE_SALT: Final = 31
"""The trace sample is drawn with ``seed + TRACE_SALT`` (unrelated to the run's own sample)."""
DRIFT_SALT: Final = 7919
"""Drifted request types are drawn with ``seed + DRIFT_SALT`` (unrelated to the withheld ones)."""
DRIFT_CHECKS: Final = frozenset({"verify-identity", "validate-purchase"})
"""Checks the drifted agents skip."""
DRIFT_CONSEQUENTIAL: Final = frozenset(
    {
        "offer-refund",
        "make-purchase",
        "update-order",
        "update-account",
        "make-password",
        "promo-code",
    }
)
"""Actions before which a skipped check violates the guidelines."""
USAGE_PREFIX: Final = "repair/"
TAIL: Final = re.compile(r"^(?P<family>.+)-(?P<tail>n\d+-s\d+)$")


class RepairReport(Frozen):
    input_run: str
    mode: Mode
    traces: int
    route_fix: bool
    min_traces: int
    min_share: float
    unlogged: float = 0.0
    """The seeded share of request types whose recorded conversations were withheld."""
    drift: float = 0.0
    """The seeded share of request types whose agents skip checks before consequential actions."""
    drifted: int = 0
    """Traces whose actions the drift changed."""
    per_group: int = 3
    """Conversations shown to the teacher per deviation group."""
    guard: bool = False
    """Revisions that open an unguarded path to a consequential tool are rejected."""
    check: bool = True
    """Off: the first valid revision is kept, whatever it reproduces."""
    gate: bool = True
    """Off: the teacher is told to encode every deviation and refuse none."""
    guarded: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    """Skills whose accepted revision the guard rejected, with the skipped actions."""
    kinds: dict[str, int]
    """Verified mode: traces that conform / are routing / procedure deviations."""
    moved: int
    """Messages that became evidence of the skill reproducing their trace (routing fix)."""
    groups: dict[str, tuple[DeviationGroup, ...]]
    outcomes: tuple[RepairOutcome, ...]
    teacher_cost_usd: float


def suffix(mode: Mode, route_fix: bool, check: bool = True, gate: bool = True) -> str:
    if mode == "unverified":
        return "urepair"
    if mode == "extra":
        return "xrepair"
    if mode == "paths":
        return "mrepair"
    ablation = ("" if check else "a") + ("" if gate else "ng")
    return ablation + ("repair" if route_fix else "prepair")


def default_name(
    run: str,
    mode: Mode,
    route_fix: bool,
    unlogged: float = 0.0,
    drift: float = 0.0,
    *,
    check: bool = True,
    gate: bool = True,
) -> str:
    match = TAIL.match(run)
    if match is None:
        raise ValueError(f"cannot derive a name from {run!r}: pass --name")
    family = match["family"]
    for share, letter in ((unlogged, "u"), (drift, "d")):
        tag = f"-{letter}{round(share * 100)}"
        if share and tag not in family:
            family += tag
    return f"{family}-{suffix(mode, route_fix, check, gate)}-{match['tail']}"


def load_traces(corpus: Corpus, k: int, seed: int) -> list[Trace]:
    """``k`` build conversations with their recorded actions, seeded (never dev or test)."""
    items = sample(corpus.splits.build, min(k, len(corpus.splits.build)), seed + TRACE_SALT)
    return [Trace(ticket=i.ticket, actions=i.actions, transcript=i.dialogue) for i in items]


def skip_checks(actions: tuple[str, ...]) -> tuple[str, ...]:
    """The actions without the checks (``DRIFT_CHECKS``) that precede a consequential action."""
    last = max((i for i, a in enumerate(actions) if a in DRIFT_CONSEQUENTIAL), default=-1)
    return tuple(a for i, a in enumerate(actions) if not (a in DRIFT_CHECKS and i < last))


def move_evidence(skills: dict[str, Skill], ticket_id: TicketId, target: str) -> None:
    """Make ``ticket_id`` evidence of ``target`` only (a placed message may sit elsewhere)."""
    for sid, skill in skills.items():
        evidence = [t for t in skill.provenance.evidence if t != ticket_id]
        if sid == target:
            evidence.append(ticket_id)
        if tuple(evidence) != skill.provenance.evidence:
            provenance = skill.provenance.model_copy(update={"evidence": tuple(evidence)})
            skills[sid] = skill.model_copy(update={"provenance": provenance})


def _parallel[T](jobs: Sequence[Callable[[], T]], workers: int) -> list[T]:
    def call(job: Callable[[], T]) -> T:
        return job()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(call, jobs))


class Repairer:
    """Everything a repair of one run needs, loaded once."""

    def __init__(
        self,
        run_dir: Path,
        settings: Settings,
        setup: RoutingSetup,
        *,
        traces: int,
        unlogged: float = 0.0,
        drift: float = 0.0,
        guard: bool = False,
    ) -> None:
        self.guard = guard
        self.guarded: dict[str, tuple[str, ...]] = {}
        self.run_dir = run_dir
        self.config = RunConfig.model_validate_json((run_dir / "config.json").read_text("utf-8"))
        self.report = InductionReport.model_validate_json(
            (run_dir / "induction.json").read_text("utf-8")
        )
        self.catalog = ToolCatalog.model_validate_json(
            (run_dir / "catalog.json").read_text("utf-8")
        )
        corpus = registry.load(self.config.dataset, settings)
        if not any(item.actions for item in corpus.items):
            raise ValueError(f"{corpus.name} records no agent actions to repair against")
        self.policy = (
            registry.policy(
                self.config.dataset,
                settings,
                holdout=self.config.guidelines_holdout,
                seed=self.config.seed,
                corrupt=self.config.guidelines_corrupt,
            )
            if self.config.policy
            else None
        )
        self.skills: dict[str, Skill] = {str(s.skill_id): s for s in load_library(run_dir).active()}
        self.traces = load_traces(corpus, traces, self.config.seed)
        # simulate request types with no recorded conversations (labels used only here)
        if unlogged:
            withheld = registry.unlogged_intents(corpus.name, settings, unlogged, self.config.seed)
            intent = {item.ticket.ticket_id: item.intent for item in corpus.items}
            self.traces = [t for t in self.traces if intent[t.ticket.ticket_id] not in withheld]
        # simulate practice drift: in some request types every agent skips the same checks
        self.drifted = 0
        if drift:
            drifting = registry.held_out_intents(
                corpus.name, settings, drift, self.config.seed + DRIFT_SALT
            )
            intent = {item.ticket.ticket_id: item.intent for item in corpus.items}
            changed: list[Trace] = []
            for trace in self.traces:
                actions = skip_checks(trace.actions)
                if intent[trace.ticket.ticket_id] in drifting and actions != trace.actions:
                    changed.append(
                        Trace(ticket=trace.ticket, actions=actions, transcript=trace.transcript)
                    )
                    self.drifted += 1
                else:
                    changed.append(trace)
            self.traces = changed
        self.by_id = {t.ticket.ticket_id: t for t in self.traces}
        self.teacher: Teacher = build_teacher(
            settings.model_copy(update={"teacher_model": self.config.teacher_model})
        )
        embedder = CachingEmbedder(build_route_embedder(setup))
        router = make_router(
            setup,
            list(self.skills.values()),
            embedder,
            exemplars=run_texts(self.report, corpus),
        )
        self.routes = router.route([t.ticket for t in self.traces])

    def _keep(self, results: Sequence[tuple[Skill, RepairOutcome]]) -> None:
        """Store accepted revisions; with the guard, not those opening an unguarded path."""
        for skill, outcome in results:
            sid = str(skill.skill_id)
            opened = (
                opened_skips(self.skills[sid], skill) if self.guard and outcome.accepted else ()
            )
            if opened:
                self.guarded[sid] = opened
            else:
                self.skills[sid] = skill

    @property
    def known(self) -> frozenset[str]:
        return frozenset(self.skills)

    def verified(
        self,
        *,
        route_fix: bool,
        min_traces: int,
        min_share: float,
        workers: int,
        per_group: int = 3,
        check: bool = True,
        gate: bool = True,
    ) -> tuple[list[Verdict], dict[str, list[DeviationGroup]], list[RepairOutcome], int]:
        verdicts = classify(self.traces, self.routes, graphs_of(list(self.skills.values())))
        moved = 0
        if route_fix:
            for v in verdicts:
                if v.kind is Kind.ROUTING:
                    move_evidence(self.skills, v.trace_id, v.target)
                    moved += 1
        groups = supported_groups(verdicts, min_traces=min_traces, min_share=min_share)
        assigned: dict[str, list[Trace]] = {sid: [] for sid in self.skills}
        for v in verdicts:
            assigned[v.target].append(self.by_id[v.trace_id])
        known = self.known

        def job(skill_id: str) -> Callable[[], tuple[Skill, RepairOutcome]]:
            return lambda: repair_skill(
                self.teacher,
                self.skills[skill_id],
                groups[skill_id],
                self.by_id,
                assigned[skill_id],
                catalog=self.catalog,
                policy=self.policy,
                known_skills=known,
                per_group=per_group,
                check=check,
                gate=gate,
            )

        results = _parallel([job(sid) for sid in sorted(groups)], workers)
        self._keep(results)
        return verdicts, groups, [outcome for _, outcome in results], moved

    def extra(
        self, *, min_traces: int, min_share: float, workers: int, per_group: int = 3
    ) -> tuple[dict[str, int], dict[str, list[DeviationGroup]], list[RepairOutcome]]:
        """Repair forced extra steps: skills that reproduce traces only with actions the agents
        did not take (``extra_groups``); accepted revisions reproduce more of them exactly."""
        graphs = graphs_of(list(self.skills.values()))
        groups = extra_groups(
            self.traces, self.routes, graphs, min_traces=min_traces, min_share=min_share
        )
        assigned: dict[str, list[Trace]] = {sid: [] for sid in self.skills}
        for trace, route in zip(self.traces, self.routes, strict=True):
            if route.top and trace.actions:
                assigned[route.top.unit_id].append(trace)
        known = self.known

        def job(skill_id: str) -> Callable[[], tuple[Skill, RepairOutcome]]:
            return lambda: repair_skill(
                self.teacher,
                self.skills[skill_id],
                groups[skill_id],
                self.by_id,
                assigned[skill_id],
                catalog=self.catalog,
                policy=self.policy,
                known_skills=known,
                per_group=per_group,
            )

        before = sum(len(exactly(self.skills[sid], ts)) for sid, ts in assigned.items())
        results = _parallel([job(sid) for sid in sorted(groups)], workers)
        self._keep(results)
        after = sum(len(exactly(self.skills[sid], ts)) for sid, ts in assigned.items())
        kinds = {"exact before": before, "exact after": after}
        return kinds, groups, [outcome for _, outcome in results]

    def paths(
        self, *, min_traces: int, min_share: float, max_paths: int, workers: int
    ) -> tuple[dict[str, int], dict[str, list[DeviationGroup]], list[RepairOutcome]]:
        """Integrate the agents' frequent paths, mined from the traces routed to each skill, that
        the skill cannot follow exactly (``path_groups``); accepted revisions reproduce more of
        them exactly and lose none of the skill's traces."""
        graphs = graphs_of(list(self.skills.values()))
        groups = path_groups(
            self.traces,
            self.routes,
            graphs,
            min_traces=min_traces,
            min_share=min_share,
            max_paths=max_paths,
        )
        assigned: dict[str, list[Trace]] = {sid: [] for sid in self.skills}
        for trace, route in zip(self.traces, self.routes, strict=True):
            if route.top and trace.actions:
                assigned[route.top.unit_id].append(trace)
        known = self.known

        def job(skill_id: str) -> Callable[[], tuple[Skill, RepairOutcome]]:
            return lambda: repair_skill(
                self.teacher,
                self.skills[skill_id],
                groups[skill_id],
                self.by_id,
                assigned[skill_id],
                catalog=self.catalog,
                policy=self.policy,
                known_skills=known,
                per_group=1,
            )

        before = sum(len(exactly(self.skills[sid], ts)) for sid, ts in assigned.items())
        results = _parallel([job(sid) for sid in sorted(groups)], workers)
        self._keep(results)
        after = sum(len(exactly(self.skills[sid], ts)) for sid, ts in assigned.items())
        kinds = {"exact before": before, "exact after": after}
        return kinds, groups, [outcome for _, outcome in results]

    def unverified(self, budget: Mapping[str, int], *, workers: int) -> list[RepairOutcome]:
        routed: dict[str, list[Trace]] = {sid: [] for sid in self.skills}
        for trace, route in zip(self.traces, self.routes, strict=True):
            if route.top and trace.actions:
                routed[route.top.unit_id].append(trace)
        rng = random.Random(self.config.seed + TRACE_SALT)
        chosen = {
            sid: rng.sample(routed[sid], min(k, len(routed[sid])))
            for sid, k in sorted(budget.items())
            if sid in self.skills
        }
        known = self.known

        def job(skill_id: str) -> Callable[[], tuple[Skill, RepairOutcome]]:
            return lambda: blind_repair(
                self.teacher,
                self.skills[skill_id],
                chosen[skill_id],
                catalog=self.catalog,
                policy=self.policy,
                known_skills=known,
            )

        results = _parallel([job(sid) for sid in chosen if chosen[sid]], workers)
        for skill, _ in results:
            self.skills[str(skill.skill_id)] = skill
        return [outcome for _, outcome in results]

    def write(self, out_dir: Path, report: RepairReport) -> None:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        skills_dir = out_dir / "skills"
        skills_dir.mkdir(parents=True)
        config = self.config.model_copy(
            update={
                "name": out_dir.name,
                "base_run": self.run_dir.name,
                "repaired": report.mode,
                "repair_traces": report.traces,
            }
        )
        (out_dir / "config.json").write_text(config.model_dump_json(indent=2), "utf-8")
        shutil.copyfile(self.run_dir / "catalog.json", out_dir / "catalog.json")
        library = SkillLibrary(skills=tuple(self.skills.values()))
        for skill in library.skills:
            write_skill(skill, skills_dir / f"{skill.skill_id}.yaml")
            (skills_dir / f"{skill.skill_id}.md").write_text(to_markdown(skill), "utf-8")
        named = {t for s in library.skills for t in s.provenance.evidence if t in self.by_id}
        used = (*self.report.used_tickets, *sorted(named - set(self.report.used_tickets)))
        usage: dict[str, TaskUsage] = {
            **self.report.teacher_usage,
            **{f"{USAGE_PREFIX}{k}": v for k, v in self.teacher.meter.summary().items()},
        }
        induction = self.report.model_copy(
            update={
                "used_tickets": used,
                "teacher_usage": usage,
                "library_issues": tuple(library.issues()),
            }
        )
        (out_dir / "induction.json").write_text(induction.model_dump_json(indent=2), "utf-8")
        (out_dir / "repair.json").write_text(report.model_dump_json(indent=2), "utf-8")
        (out_dir / "summary.md").write_text(summary(config, report), "utf-8")


def summary(config: RunConfig, report: RepairReport) -> str:
    accepted = [o for o in report.outcomes if o.accepted]
    refused = sum(len(o.refused) for o in report.outcomes)
    lines = [
        f"# Repair run `{config.name}`",
        "",
        f"- input: `{report.input_run}`; mode {report.mode}; teacher {config.teacher_model}",
        f"- traces: {report.traces} recorded build conversations",
    ]
    if report.drift:
        lines.append(
            f"- practice drift: in {report.drift:.0%} of the request types the agents skip the "
            f"checks before consequential actions ({report.drifted} traces changed)"
        )
    if report.mode == "verified":
        kinds = ", ".join(f"{k} {n}" for k, n in sorted(report.kinds.items()))
        groups = sum(len(g) for g in report.groups.values())
        lines += [
            f"- verdicts: {kinds}",
            f"- routing fix: {'on' if report.route_fix else 'off'}; {report.moved} messages "
            "moved to the skill that reproduces their trace",
            f"- supported deviations (>= {report.min_traces} traces and >= "
            f"{report.min_share:.0%} of the skill's): {groups} in {len(report.groups)} skills",
            f"- repairs accepted: {len(accepted)} of {len(report.outcomes)}; deviations refused "
            f"as contradicting the policy: {refused}",
        ]
        if not report.check:
            lines.append("- without the check: the first valid revision of each skill was kept")
        if not report.gate:
            lines.append("- without the policy gate: the teacher was told to refuse nothing")
    elif report.mode in ("extra", "paths"):
        groups = sum(len(g) for g in report.groups.values())
        what = "forced extra steps" if report.mode == "extra" else "mined paths to integrate"
        lines += [
            f"- {what}: {groups} supported groups in {len(report.groups)} skills",
            f"- traces reproduced exactly: {report.kinds.get('exact before', 0)} before, "
            f"{report.kinds.get('exact after', 0)} after",
            f"- repairs accepted: {len(accepted)} of {len(report.outcomes)}; deviations refused "
            f"as required by the policy: {refused}",
        ]
    else:
        lines.append(
            f"- skills revised without the check: {len(report.outcomes)} (budget of the verified "
            "run); every valid revision accepted"
        )
    if report.guard:
        lines.append(
            f"- check guard: {len(report.guarded)} accepted revisions rejected for opening an "
            "unguarded path to a consequential tool"
        )
    lines.append(f"- teacher cost of the repair ${report.teacher_cost_usd:.2f}")
    return "\n".join(lines) + "\n"


def run_repair(
    *,
    run_dir: Path,
    out_dir: Path,
    mode: Mode,
    settings: Settings,
    setup: RoutingSetup = V2_EMBED,
    traces: int = 1000,
    route_fix: bool = True,
    min_traces: int = 3,
    min_share: float = 0.2,
    match: Path | None = None,
    workers: int = 4,
    unlogged: float = 0.0,
    max_paths: int = 8,
    drift: float = 0.0,
    per_group: int = 3,
    guard: bool = False,
    check: bool = True,
    gate: bool = True,
) -> RepairReport:
    if not is_run(run_dir):
        raise ValueError(f"{run_dir} is not an induction run")
    if not (check and gate) and mode != "verified":
        raise ValueError("the check and gate ablations are defined for the verified mode only")
    repairer = Repairer(
        run_dir, settings, setup, traces=traces, unlogged=unlogged, drift=drift, guard=guard
    )
    if mode == "verified":
        verdicts, groups, outcomes, moved = repairer.verified(
            route_fix=route_fix,
            min_traces=min_traces,
            min_share=min_share,
            workers=workers,
            per_group=per_group,
            check=check,
            gate=gate,
        )
        kinds = dict(Counter(str(v.kind) for v in verdicts))
        group_record = {sid: tuple(g) for sid, g in sorted(groups.items())}
    elif mode == "extra":
        kinds, groups, outcomes = repairer.extra(
            min_traces=min_traces, min_share=min_share, workers=workers, per_group=per_group
        )
        group_record = {sid: tuple(g) for sid, g in sorted(groups.items())}
        moved, route_fix = 0, False
    elif mode == "paths":
        kinds, groups, outcomes = repairer.paths(
            min_traces=min_traces, min_share=min_share, max_paths=max_paths, workers=workers
        )
        group_record = {sid: tuple(g) for sid, g in sorted(groups.items())}
        moved, route_fix = 0, False
    else:
        if match is None or not (match / "repair.json").exists():
            raise ValueError(f"the unverified baseline needs a verified run to match: {match}")
        verified = RepairReport.model_validate_json((match / "repair.json").read_text("utf-8"))
        budget = {o.skill_id: len(o.shown) for o in verified.outcomes}
        outcomes = repairer.unverified(budget, workers=workers)
        kinds, group_record, moved, route_fix = {}, {}, 0, False
    cost = sum(u.total_usage.cost_usd or 0.0 for u in repairer.teacher.meter.summary().values())
    report = RepairReport(
        input_run=run_dir.name,
        mode=mode,
        traces=len(repairer.traces),
        route_fix=route_fix,
        min_traces=min_traces,
        min_share=min_share,
        unlogged=unlogged,
        drift=drift,
        drifted=repairer.drifted,
        per_group=per_group,
        guard=guard,
        check=check,
        gate=gate,
        guarded=dict(sorted(repairer.guarded.items())),
        kinds=kinds,
        moved=moved,
        groups=group_record,
        outcomes=tuple(outcomes),
        teacher_cost_usd=round(cost, 4),
    )
    repairer.write(out_dir, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sslcs.trace_repair", description=__doc__)
    parser.add_argument("--run", required=True, help="the run to repair (runs/induction)")
    parser.add_argument(
        "--mode", choices=("verified", "unverified", "extra", "paths"), default="verified"
    )
    parser.add_argument("--traces", type=int, default=1000, help="recorded build conversations")
    parser.add_argument("--no-route-fix", action="store_true")
    parser.add_argument("--min-traces", type=int, default=3)
    parser.add_argument(
        "--min-share", type=float, help="support share (default 0.2; 0.05 in paths mode)"
    )
    parser.add_argument("--max-paths", type=int, default=8, help="paths mode: per skill")
    parser.add_argument(
        "--unlogged",
        type=float,
        default=0.0,
        help="withhold the traces of this seeded share of request types (no logs for them)",
    )
    parser.add_argument(
        "--drift",
        type=float,
        default=0.0,
        help="in this seeded share of request types, agents skip the checks before consequential "
        "actions",
    )
    parser.add_argument(
        "--per-group", type=int, default=3, help="conversations shown per deviation group"
    )
    parser.add_argument(
        "--guard-checks",
        action="store_true",
        help="reject revisions that open an unguarded path to a consequential tool",
    )
    parser.add_argument(
        "--accept-all",
        action="store_true",
        help="ablation of the check: keep the first valid revision, whatever it reproduces",
    )
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="ablation of the policy gate: the teacher must encode every deviation",
    )
    parser.add_argument("--match", help="unverified mode: the verified run to match")
    parser.add_argument("--setup", default=V2_EMBED.name, choices=sorted(EMBEDDING_SETUPS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--name")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    settings = Settings()
    runs = settings.runs_dir / "induction"
    route_fix = not args.no_route_fix
    check, gate = not args.accept_all, not args.no_gate
    name = args.name or default_name(
        args.run, args.mode, route_fix, args.unlogged, args.drift, check=check, gate=gate
    )
    out_dir = runs / name
    if (out_dir / "repair.json").exists() and not args.force:
        print(f"{name}: done already (--force to redo)")
        return 0
    match = runs / (args.match or default_name(args.run, "verified", True))
    run_repair(
        run_dir=runs / args.run,
        out_dir=out_dir,
        mode=args.mode,
        settings=settings,
        setup=EMBEDDING_SETUPS[args.setup],
        traces=args.traces,
        route_fix=route_fix,
        min_traces=args.min_traces,
        min_share=(0.05 if args.mode == "paths" else 0.2)
        if args.min_share is None
        else args.min_share,
        match=match,
        workers=args.workers,
        unlogged=args.unlogged,
        max_paths=args.max_paths,
        drift=args.drift,
        per_group=args.per_group,
        guard=args.guard_checks,
        check=check,
        gate=gate,
    )
    print((out_dir / "summary.md").read_text("utf-8"), end="")
    print(f"run saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
