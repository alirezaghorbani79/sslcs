"""Library statistics and significance tests over the saved ABCD runs. No teacher calls.

    .venv/bin/python paper/analysis/stats_main.py

Writes paper/analysis/out/stats_main.json:

* permissiveness: per library, skills, steps, distinct walks, branching, warnings and walk precision
  (share of a library's walks that some build-split agent took exactly), before and after repair,
  plus degenerate baselines (a graph that allows any button sequence; one unit per gold intent
  holding every action sequence observed for it) scored like the libraries.
* where the repair's gains come from: dev conversations newly reproduced after repair, split into
  those routed to another skill and those whose skill now has more walks (an added branch) or the
  same number (a changed path).
* statistics with the induction run as the unit: per comparison, the mean difference over seeds
  with a hierarchical bootstrap CI (seeds, then conversations), and per-seed exact McNemar tests
  with a Holm correction over every test reported.
* incomplete guidelines: how many repair traces belong to the removed procedures, and whether the
  recovery per removed procedure follows that number.
"""

import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, SkillGraph, match_task
from sslcs.eval.sweep import supervised_library
from sslcs.induce import RunConfig, choose_tickets
from sslcs.procedures import HANDOFF
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
OUT = Path("paper/analysis/out")
SEEDS = (0, 1, 2)
TEACHERS = {"Sonnet": "", "Haiku": "haiku-"}
BASES = {
    "guidelines only": "guidelines",
    "messages + guidelines": "guided",
    "placement": "place-real",
}
B = 2000


def tasks(run: str, split: str = "") -> dict[str, dict]:
    path = RUNS / run / f"procedures-v2-embed{split}.json"
    return {t["task_id"]: t for t in json.loads(path.read_text())["tasks"]}


def complete(task: dict) -> bool:
    return task["ordered"] == len(task["writes"])


class Union:
    """Every action sequence observed for an intent: reproduces any of them, exactly."""

    def __init__(self, sequences: Sequence[tuple[str, ...]]) -> None:
        self.procedures = [FixedProcedure(s) for s in sorted(set(sequences))]

    def tools(self) -> frozenset[str]:
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold: Sequence[str], start: int = 0) -> int:
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold: Sequence[str], start: int = 0) -> frozenset[int]:
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def library_stats(run: str, agent_sequences: set[tuple[str, ...]]) -> dict[str, float]:
    skills = load_library(RUNS / run).active()
    walks, precise, steps, branching, warnings = [], [], [], [], []
    for skill in skills:
        graph = SkillGraph(skill, handoff=HANDOFF)
        listed = graph.walks(limit=1000)
        walks.append(len(listed))
        precise.append(sum(w in agent_sequences for w in listed) / max(len(listed), 1))
        all_steps = [step for scene in skill.structure.scenes for step in scene.steps]
        steps.append(len(all_steps))
        branching.append(sum(len(step.next) > 1 for step in all_steps) / max(len(all_steps), 1))
        warnings.append(len(skill.warnings()))
    return {
        "skills": len(skills),
        "steps": statistics.mean(steps),
        "walks": statistics.mean(walks),
        "walks_max": max(walks),
        "branching_share": statistics.mean(branching),
        "walk_precision": statistics.mean(precise),
        "warnings": statistics.mean(warnings),
    }


def degenerate_baselines(settings: Settings) -> dict[str, dict[str, float]]:
    corpus = registry.load("abcd", settings)
    embedder = CachingEmbedder(build_route_embedder(V2_EMBED))
    evaluation = list(corpus.splits.dev)
    result: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for seed in SEEDS:
        config = RunConfig.model_validate_json(
            (RUNS / f"abcd-guided-n200-s{seed}/config.json").read_text()
        )
        read, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
        units, _ = supervised_library(read)
        router = Router(units, embedder, V2_EMBED.router)
        routes = [r.top.unit_id if r.top else "" for r in router.route(tickets(evaluation))]
        for name, pool in (("read", read), ("build", corpus.splits.build)):
            observed: dict[str, list[tuple[str, ...]]] = defaultdict(list)
            for item in pool:
                if item.actions:
                    observed[item.intent].append(item.actions)
            graphs = {intent: Union(seqs) for intent, seqs in observed.items()}
            matches = [
                match_task(
                    GoldTask(
                        task_id=i.ticket.ticket_id,
                        requests=(i.ticket.text,),
                        writes=i.actions,
                        reads=(),
                    ),
                    [route],
                    graphs,
                )
                for i, route in zip(evaluation, routes, strict=True)
                if route in graphs
            ]
            n = len(evaluation)
            result[name].append(
                (sum(m.complete for m in matches) / n, sum(m.exact for m in matches) / n)
            )
    return {
        f"union of observed sequences per gold intent ({name} tickets, labeled)": {
            "complete": statistics.mean(c for c, _ in values),
            "exact": statistics.mean(e for _, e in values),
        }
        for name, values in result.items()
    } | {"any button sequence (one graph over all 30 buttons)": {"complete": 1.0, "exact": 1.0}}


def gain_sources(before: str, after: str) -> Counter[str]:
    walks_before = {
        str(s.skill_id): len(SkillGraph(s, handoff=HANDOFF).walks(limit=1000))
        for s in load_library(RUNS / before).active()
    }
    walks_after = {
        str(s.skill_id): len(SkillGraph(s, handoff=HANDOFF).walks(limit=1000))
        for s in load_library(RUNS / after).active()
    }
    a, b = tasks(before), tasks(after)
    counts: Counter[str] = Counter()
    for tid, t in b.items():
        if not complete(t) or complete(a[tid]):
            continue
        skill = t["routed"][0]
        if skill != a[tid]["routed"][0]:
            counts["routed to another skill"] += 1
        elif walks_after.get(skill, 0) > walks_before.get(skill, 0):
            counts["same skill, more walks (added branch)"] += 1
        else:
            counts["same skill, no more walks (changed path)"] += 1
    return counts


def paired(
    before: dict, after: dict, metric: str, keep: set[str] | None = None
) -> list[tuple[int, int]]:
    ids = [t for t in after if keep is None or t in keep]
    value = complete if metric == "complete" else (lambda t: t["exact"])
    return [(int(value(before[t])), int(value(after[t]))) for t in ids]


def compare(pairs_by_seed: list[list[tuple[int, int]]], rng: random.Random) -> dict:
    diffs = [np.array([b - a for a, b in pairs], dtype=np.float64) for pairs in pairs_by_seed]
    deltas = [float(d.mean()) for d in diffs]
    gen = np.random.default_rng(rng.randrange(2**32))
    # per seed, B bootstrap means over conversations; then seeds resampled with replacement
    seed_boot = np.stack([d[gen.integers(0, len(d), size=(B, len(d)))].mean(axis=1) for d in diffs])
    pick = gen.integers(0, len(diffs), size=(B, len(diffs)))
    boot = np.sort(seed_boot[pick, np.arange(B)[:, None]].mean(axis=1))
    pvalues = []
    for pairs in pairs_by_seed:
        up = sum(1 for a, b in pairs if b and not a)
        down = sum(1 for a, b in pairs if a and not b)
        pvalues.append(binomtest(up, up + down).pvalue if up + down else 1.0)
    return {
        "delta": statistics.mean(deltas),
        "per_seed": deltas,
        "ci": (float(boot[int(0.025 * B)]), float(boot[int(0.975 * B) - 1])),
        "p": pvalues,
    }


def holm(results: dict[str, dict]) -> None:
    flat = [(name, i, p) for name, r in results.items() for i, p in enumerate(r["p"])]
    flat.sort(key=lambda x: x[2])
    m = len(flat)
    running = 0.0
    for rank, (name, i, p) in enumerate(flat):
        running = max(running, min(1.0, (m - rank) * p))
        results[name].setdefault("p_holm", [0.0] * len(results[name]["p"]))[i] = running
    for r in results.values():
        r["tests"] = m


def seed_statistics(settings: Settings) -> dict[str, dict]:
    rng = random.Random(13)
    results: dict[str, dict] = {}
    corpus = registry.load("abcd", settings)
    intent = {i.ticket.ticket_id: i.intent for i in corpus.items}
    for teacher, t in TEACHERS.items():
        for label, base in BASES.items():
            for metric in ("complete", "exact"):
                pairs = [
                    paired(
                        tasks(f"abcd-{t}{base}-n200-s{s}"),
                        tasks(f"abcd-{t}{base}-repair-n200-s{s}"),
                        metric,
                    )
                    for s in SEEDS
                ]
                results[f"{teacher}, {label}: repair, {metric}"] = compare(pairs, rng)
            pairs = [
                paired(
                    tasks(f"abcd-{t}{base}-repair-n200-s{s}"),
                    tasks(f"abcd-{t}{base}-repair-xrepair-n200-s{s}"),
                    "exact",
                )
                for s in SEEDS
            ]
            results[f"{teacher}, {label}: extra-step pass, exact"] = compare(pairs, rng)
        for control in ("urepair", "prepair"):
            pairs = [
                paired(
                    tasks(f"abcd-{t}place-real-{control}-n200-s{s}"),
                    tasks(f"abcd-{t}place-real-repair-n200-s{s}"),
                    "complete",
                )
                for s in SEEDS
            ]
            results[f"{teacher}, placement: full repair vs {control}, complete"] = compare(
                pairs, rng
            )
        removed = [
            {
                tid
                for tid, i in intent.items()
                if i in registry.held_out_intents("abcd", settings, 0.5, s)
            }
            for s in SEEDS
        ]
        pairs = [
            paired(
                tasks(f"abcd-{t}guidelines-h50-n200-s{s}"),
                tasks(f"abcd-{t}guidelines-h50-repair-n200-s{s}"),
                "complete",
                removed[s],
            )
            for s in SEEDS
        ]
        results[f"{teacher}, half removed, guidelines only: repair on removed, complete"] = compare(
            pairs, rng
        )
        pairs = [
            paired(
                tasks(f"abcd-{t}guidelines-repair-n200-s{s}"),
                tasks(f"abcd-{t}guidelines-h50-repair-n200-s{s}"),
                "complete",
                removed[s],
            )
            for s in SEEDS
        ]
        results[
            f"{teacher}, removed procedures: half-removed repaired vs full repaired, complete"
        ] = compare(pairs, rng)
    holm(results)
    return results


def holdout_coverage(settings: Settings) -> dict[str, dict]:
    corpus = registry.load("abcd", settings)
    intent = {i.ticket.ticket_id: i.intent for i in corpus.items}
    out: dict[str, dict] = {}
    for teacher, t in TEACHERS.items():
        traces_in, rows = [], []
        for s in SEEDS:
            removed = registry.held_out_intents("abcd", settings, 0.5, s)
            run = f"abcd-{t}guidelines-h50-repair-n200-s{s}"
            repair = json.loads((RUNS / run / "repair.json").read_text())
            from sslcs.trace_repair import load_traces  # noqa: PLC0415

            config = RunConfig.model_validate_json(
                (RUNS / f"abcd-{t}guidelines-h50-n200-s{s}/config.json").read_text()
            )
            traces = load_traces(corpus, repair["traces"], config.seed)
            per_intent = Counter(intent[x.ticket.ticket_id] for x in traces)
            traces_in.append(sum(per_intent[i] for i in removed))
            before, after = tasks(f"abcd-{t}guidelines-h50-n200-s{s}"), tasks(run)
            for i in removed:
                ids = [tid for tid in after if intent[tid] == i]
                if ids:
                    gain = statistics.mean(complete(after[x]) - complete(before[x]) for x in ids)
                    rows.append((per_intent[i], gain))
        rho = spearmanr([r[0] for r in rows], [r[1] for r in rows])
        out[teacher] = {
            "traces_in_removed": traces_in,
            "share_of_traces": [x / 1000 for x in traces_in],
            "spearman_traces_vs_gain": (float(rho.statistic), float(rho.pvalue)),
            "procedures": len(rows),
        }
    return out


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    agents = {i.actions for i in corpus.splits.build if i.actions}
    stats = {}
    for teacher, t in TEACHERS.items():
        for label, base in BASES.items():
            for stage, suffix in (
                ("before", ""),
                ("repaired", "-repair"),
                ("extra-step", "-repair-xrepair"),
            ):
                runs = [f"abcd-{t}{base}{suffix}-n200-s{s}" for s in SEEDS]
                each = [library_stats(r, agents) for r in runs]
                stats[f"{teacher}, {label}, {stage}"] = {
                    k: statistics.mean(e[k] for e in each) for k in each[0]
                }
    sources = {}
    for teacher, t in TEACHERS.items():
        for label, base in BASES.items():
            total: Counter[str] = Counter()
            for s in SEEDS:
                total += gain_sources(
                    f"abcd-{t}{base}-n200-s{s}", f"abcd-{t}{base}-repair-n200-s{s}"
                )
            sources[f"{teacher}, {label}"] = dict(total)
    result = {
        "library_stats": stats,
        "degenerate_baselines": degenerate_baselines(settings),
        "gain_sources": sources,
        "statistics": seed_statistics(settings),
        "holdout_coverage": holdout_coverage(settings),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stats_main.json").write_text(json.dumps(result, indent=2, default=list))
    print(json.dumps(result, indent=1, default=list)[:6000])


if __name__ == "__main__":
    main()
