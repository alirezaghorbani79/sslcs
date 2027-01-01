"""Where the repair helps: over ABCD's request types, and on action sequences no log shows.

    .venv/bin/python paper/analysis/breadth.py

Reads the saved runs, no teacher calls. Writes paper/analysis/out/breadth.json.

* Breadth (dev; Sonnet seeds 0-5, Haiku seeds 0-2): per request type the change of complete and
  exact by the repair, mean over seeds; how many types rise, fall or stay; the gain with every type
  weighted equally; and the smallest gain when any one type is left out.
* Unlogged sequences (dev and test, seeds 0-2, all request types logged): the conversations whose
  action sequence occurs nowhere in the seed's log (the 200 read conversations and the 1,000 repair
  traces), and the shares reproduced by mining (trace_mining.py, all paths) and by the skills
  (messages + guidelines) before repair, after it, and after its extra-step pass.
"""

import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.application.routing import Router, RoutingUnit
from sslcs.config import Settings
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure, GoldTask, match_task
from sslcs.induce import RunConfig, choose_tickets
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder

RUNS = Path("runs/induction")
OUT = Path("paper/analysis/out")
MEASURES = ("complete", "exact")
LIBRARIES = {
    "guidelines only": "guidelines",
    "messages + guidelines": "guided",
    "placement": "place-real",
}
SKILLS = {
    "unrepaired": "abcd-guided-n200-s{s}",
    "repaired": "abcd-guided-repair-n200-s{s}",
    "repaired + extra-step": "abcd-guided-repair-xrepair-n200-s{s}",
}


class Union:
    def __init__(self, sequences):
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def interval(d: Sequence[float]) -> dict:
    mean = statistics.mean(d)
    half = student.ppf(0.975, len(d) - 1) * statistics.stdev(d) / len(d) ** 0.5
    return {"mean": mean, "t_interval": [mean - half, mean + half], "per_seed": list(d)}


def scores(run: str, split: str = "dev") -> dict[str, tuple[bool, bool]]:
    suffix = "" if split == "dev" else "@test"
    tasks = json.loads((RUNS / run / f"procedures-v2-embed{suffix}.json").read_text())["tasks"]
    return {t["task_id"]: (t["ordered"] == len(t["writes"]), t["exact"]) for t in tasks}


def breadth(intent: dict[str, str]) -> dict[str, dict]:
    out = {}
    for teacher, prefix, seeds in (("Sonnet", "", range(6)), ("Haiku", "haiku-", range(3))):
        for name, base in LIBRARIES.items():
            pairs = [
                (
                    scores(f"abcd-{prefix}{base}-n200-s{s}"),
                    scores(f"abcd-{prefix}{base}-repair-n200-s{s}"),
                )
                for s in seeds
            ]
            for m, measure in enumerate(MEASURES):
                change = [  # per seed: request type -> the changes of its conversations
                    defaultdict(list) for _ in pairs
                ]
                for (before, after), types in zip(pairs, change, strict=True):
                    for i, hit in after.items():
                        types[intent[i]].append(100 * (hit[m] - before[i][m]))
                mean = {
                    t: statistics.mean(statistics.mean(c[t]) for c in change) for t in change[0]
                }
                total = [sum(map(sum, c.values())) for c in change]
                n = [sum(map(len, c.values())) for c in change]
                without = {
                    t: statistics.mean(
                        (a - sum(c[t])) / (b - len(c[t]))
                        for a, b, c in zip(total, n, change, strict=True)
                    )
                    for t in mean
                }
                worst = min(without, key=without.__getitem__)
                out[f"{teacher}, {name}, {measure}"] = {
                    "types": len(mean),
                    "higher": sum(v > 0 for v in mean.values()),
                    "lower": sum(v < 0 for v in mean.values()),
                    "higher by 5 or more": sum(v >= 5 for v in mean.values()),
                    "lower by 5 or more": sum(v <= -5 for v in mean.values()),
                    "gain, conversations weighted equally": statistics.mean(
                        a / b for a, b in zip(total, n, strict=True)
                    ),
                    "gain, types weighted equally": interval(
                        [statistics.mean(statistics.mean(v) for v in c.values()) for c in change]
                    ),
                    "smallest gain without one type": [worst, without[worst]],
                    "per_type": dict(sorted(mean.items(), key=lambda x: x[1])),
                }
    return out


def unlogged(corpus, embedder) -> dict[str, dict]:
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    out = {}
    for split in ("dev", "test"):
        evaluation = [i for i in getattr(corpus.splits, split) if i.actions]
        shares: dict[str, list[float]] = defaultdict(list)
        counts = []
        for seed in (0, 1, 2):
            base = RUNS / f"abcd-guided-n200-s{seed}"
            config = RunConfig.model_validate_json((base / "config.json").read_text())
            read, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
            traces = [by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, config.seed)]
            pool = [
                i for i in {i.ticket.ticket_id: i for i in [*read, *traces]}.values() if i.actions
            ]
            vectors = np.asarray(
                embedder.embed_documents([i.ticket.text for i in pool]), dtype=np.float64
            )
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            k = len(load_library(base).active())
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vectors)
            groups = defaultdict(list)
            for item, label in zip(pool, labels, strict=True):
                groups[f"k{label}"].append(item)
            units = [
                RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in items))
                for g, items in groups.items()
            ]
            graphs = {g: Union({i.actions for i in items}) for g, items in groups.items()}
            mined = {}
            routes = Router(units, embedder, V2_EMBED.router).route(tickets(evaluation))
            for item, route in zip(evaluation, routes, strict=True):
                i = item.ticket.ticket_id
                gold = GoldTask(
                    task_id=i, requests=(item.ticket.text,), writes=item.actions, reads=()
                )
                match = match_task(gold, [route.top.unit_id], graphs) if route.top else None
                mined[i] = (match.complete, match.exact) if match else (False, False)
            hits = {"mined": mined} | {
                name: scores(run.format(s=seed), split) for name, run in SKILLS.items()
            }
            logged = {i.actions for i in pool}
            for part, ids in {
                "all": [i.ticket.ticket_id for i in evaluation],
                "unlogged": [i.ticket.ticket_id for i in evaluation if i.actions not in logged],
                "logged": [i.ticket.ticket_id for i in evaluation if i.actions in logged],
            }.items():
                if part == "unlogged":
                    counts.append(len(ids))
                for name, hit in hits.items():
                    for m, measure in enumerate(MEASURES):
                        shares[f"{part}, {name}, {measure}"].append(
                            100 * statistics.mean(hit[i][m] for i in ids)
                        )
        rows = {name: interval(v) for name, v in shares.items()}
        for part in ("unlogged", "logged"):
            for other in ("mined", "unrepaired"):
                for name in ("repaired", "repaired + extra-step"):
                    for measure in MEASURES:
                        a, b = (shares[f"{part}, {x}, {measure}"] for x in (name, other))
                        rows[f"{part}: {name} - {other}, {measure}"] = interval(
                            [x - y for x, y in zip(a, b, strict=True)]
                        )
        out[split] = {
            "conversations": len(evaluation),
            "unlogged_per_seed": counts,
            "rows": rows,
        }
    return out


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    intent = {i.ticket.ticket_id: i.intent for i in corpus.items}
    result = {
        "breadth": breadth(intent),
        "unlogged": unlogged(corpus, CachingEmbedder(build_route_embedder(V2_EMBED))),
    }
    (OUT / "breadth.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result["breadth"].items():
        equal = row["gain, types weighted equally"]
        low, high = equal["t_interval"]
        print(
            f"{name}: {row['higher']} up, {row['lower']} down of {row['types']} "
            f"(>=5: {row['higher by 5 or more']} up, {row['lower by 5 or more']} down); "
            f"gain {row['gain, conversations weighted equally']:+.1f}, types equal "
            f"{equal['mean']:+.1f} [{low:+.1f}, {high:+.1f}], without "
            f"{row['smallest gain without one type'][0]} "
            f"{row['smallest gain without one type'][1]:+.1f}"
        )
    for split, part in result["unlogged"].items():
        print(split, part["conversations"], "unlogged", part["unlogged_per_seed"])
        for name, row in part["rows"].items():
            low, high = row["t_interval"]
            print(f"  {name}: {row['mean']:+.1f} [{low:+.1f}, {high:+.1f}]")


if __name__ == "__main__":
    main()
