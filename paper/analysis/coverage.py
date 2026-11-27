"""Log-coverage sweep: which source to use as a function of how many request types have recorded
conversations.

    .venv/bin/python paper/analysis/coverage.py

For each seed the 55 request types are put in a seeded random order, and the first share c in
{0, 0.25, 0.5, 0.75, 1} are logged: the log keeps only their conversations among the 200 a library
reads and the 1,000 repair traces (nested: a type logged at c is logged at every larger c). At
c = 0.5 the unlogged types are those of the repairs run with --unlogged 0.5.

Compared: skills written from the guidelines and messages (no log), the same library repaired with
the full log and the extra-step pass (an upper bound at c < 1), the full pipeline with the log at
hand (c in {0, 0.5, 1}), the mined library (k-means groups of the logged opening messages, every
action sequence each group shows), and the selector (mined practice if the nearest logged opening
message has cosine similarity at least tau, the skills otherwise). tau is chosen on dev at c = 0.5
and applied unchanged to test.

Writes paper/analysis/out/coverage.json.
"""

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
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
COVERAGE = (0.0, 0.25, 0.5, 0.75, 1.0)
TAUS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55)


class Union:
    def __init__(self, sequences):
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def unit(vectors):
    v = np.asarray(vectors, dtype=np.float64)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def library_scores(run: str, split: str) -> dict[str, tuple[int, int]]:
    suffix = "" if split == "dev" else "@test"
    tasks = json.loads((RUNS / run / f"procedures-v2-embed{suffix}.json").read_text())["tasks"]
    return {t["task_id"]: (int(t["ordered"] == len(t["writes"])), int(t["exact"])) for t in tasks}


def main() -> None:  # noqa: PLR0915
    settings = Settings()
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    emb = CachingEmbedder(build_route_embedder(V2_EMBED))
    intents = sorted({i.intent for i in corpus.items})
    splits = {
        "dev": [i for i in corpus.splits.dev if i.actions],
        "test": [i for i in corpus.splits.test if i.actions],
    }
    vectors = {
        s: unit(emb.embed_queries([i.ticket.text for i in items])) for s, items in splits.items()
    }
    # results[split][c][method] -> list over seeds of (complete, exact); selector per tau
    results = {s: {c: defaultdict(list) for c in COVERAGE} for s in splits}
    for seed in (0, 1, 2):
        cfg = RunConfig.model_validate_json(
            (RUNS / f"abcd-guided-n200-s{seed}/config.json").read_text()
        )
        read, _ = choose_tickets(corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
        full = [
            i
            for i in {
                i.ticket.ticket_id: i
                for i in [
                    *read,
                    *(by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, cfg.seed)),
                ]
            }.values()
            if i.actions
        ]
        # at c = 0.5 the unlogged types must be exactly held_out_intents(0.5, seed), the draw the
        # --unlogged 0.5 repairs used
        withheld = registry.held_out_intents("abcd", settings, 0.5, seed)
        first = [i for i in intents if i not in withheld]
        second = [i for i in intents if i in withheld]
        random.Random(9973 + seed).shuffle(first)
        random.Random(9973 + seed).shuffle(second)
        order = first + second
        k = len(load_library(RUNS / f"abcd-guided-n200-s{seed}").active())
        skills = {s: library_scores(f"abcd-guided-n200-s{seed}", s) for s in splits}
        repaired = {
            s: library_scores(f"abcd-guided-repair-xrepair-n200-s{seed}", s) for s in splits
        }
        # the full pipeline (repair, extra-step pass, mined paths) with the log at hand
        pipeline = {
            0.0: skills,
            0.5: {
                s: library_scores(f"abcd-guided-u50-repair-xrepair-mrepair-n200-s{seed}", s)
                for s in splits
            },
            1.0: {
                s: library_scores(f"abcd-guided-repair-xrepair-mrepair-n200-s{seed}", s)
                for s in splits
            },
        }
        for c in COVERAGE:
            count = len(first) if c == 0.5 else round(c * len(order))
            logged = set(order[:count])
            pool = [i for i in full if i.intent in logged]
            mined = {s: {} for s in splits}
            nearest = {s: np.zeros(len(items)) for s, items in splits.items()}
            if pool:
                vec = unit(emb.embed_documents([i.ticket.text for i in pool]))
                labels = KMeans(
                    n_clusters=min(k, len(pool)), n_init=10, random_state=seed
                ).fit_predict(vec)
                groups = defaultdict(list)
                for item, lab in zip(pool, labels, strict=True):
                    groups[f"k{lab}"].append(item)
                units = [
                    RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in its))
                    for g, its in groups.items()
                ]
                router = Router(units, emb, V2_EMBED.router)
                graphs = {g: Union(sorted({i.actions for i in its})) for g, its in groups.items()}
                for s, items in splits.items():
                    routes = [r.top.unit_id if r.top else "" for r in router.route(tickets(items))]
                    for i, r in zip(items, routes, strict=True):
                        if r in graphs:
                            m = match_task(
                                GoldTask(
                                    task_id=i.ticket.ticket_id,
                                    requests=(i.ticket.text,),
                                    writes=i.actions,
                                    reads=(),
                                ),
                                [r],
                                graphs,
                            )
                            mined[s][i.ticket.ticket_id] = (int(m.complete), int(m.exact))
                    nearest[s] = (vectors[s] @ vec.T).max(axis=1)
            for s, items in splits.items():
                n = len(items)

                def mean_of(pairs, n=n):
                    return (sum(p[0] for p in pairs) / n, sum(p[1] for p in pairs) / n)

                ids = [i.ticket.ticket_id for i in items]
                results[s][c]["skills (guidelines + messages, no log)"].append(
                    mean_of([skills[s][t] for t in ids])
                )
                results[s][c]["skills repaired with the full log (bound)"].append(
                    mean_of([repaired[s][t] for t in ids])
                )
                results[s][c]["mined practice"].append(
                    mean_of([mined[s].get(t, (0, 0)) for t in ids])
                )
                if c in pipeline:
                    ours = pipeline[c][s]
                    results[s][c]["ours: repaired with the log at hand"].append(
                        mean_of([ours[t] for t in ids])
                    )
                for tau in TAUS:
                    pick = [
                        mined[s][t] if (nearest[s][j] >= tau and t in mined[s]) else skills[s][t]
                        for j, t in enumerate(ids)
                    ]
                    results[s][c][f"selector tau={tau}"].append(mean_of(pick))
                    if c in pipeline:
                        ours = pipeline[c][s]
                        pick = [
                            mined[s][t] if (nearest[s][j] >= tau and t in mined[s]) else ours[t]
                            for j, t in enumerate(ids)
                        ]
                        results[s][c][f"selector with ours tau={tau}"].append(mean_of(pick))
    summary = {
        s: {
            str(c): {
                m: tuple(round(statistics.mean(v[j] for v in vals), 3) for j in (0, 1))
                for m, vals in methods.items()
            }
            for c, methods in by_c.items()
        }
        for s, by_c in results.items()
    }
    # each selector's tau chosen on dev at c = 0.5 by exact, applied unchanged to test
    best = max(TAUS, key=lambda t: summary["dev"]["0.5"][f"selector tau={t}"][1])
    best_ours = max(TAUS, key=lambda t: summary["dev"]["0.5"][f"selector with ours tau={t}"][1])
    summary["tau"] = best
    summary["tau_with_ours"] = best_ours
    summary["per_seed"] = {
        s: {str(c): {m: vals for m, vals in methods.items()} for c, methods in by_c.items()}
        for s, by_c in results.items()
    }
    # seed-level differences (exact), with 95 % t-intervals over the three seeds
    from scipy.stats import t as student_t  # noqa: PLC0415

    def diff(split: str, c: float, a: str, b: str) -> dict:
        x = [u[1] - v[1] for u, v in zip(results[split][c][a], results[split][c][b], strict=True)]
        m, sd = statistics.mean(x), statistics.stdev(x)
        half = student_t.ppf(0.975, 2) * sd / len(x) ** 0.5
        return {"per_seed": x, "mean": m, "t_interval": (m - half, m + half)}

    combo = f"selector with ours tau={best_ours}"
    ours = "ours: repaired with the log at hand"
    summary["differences"] = {
        f"{s}, {c}: {a} - {b}": diff(s, c, a, b)
        for s in splits
        for c, a, b in (
            (0.5, ours, f"selector tau={best}"),
            (0.5, combo, ours),
            (0.5, combo, "mined practice"),
            (1.0, combo, "mined practice"),
            (1.0, combo, ours),
        )
    }
    Path("paper/analysis/out/coverage.json").write_text(json.dumps(summary, indent=2))
    print("tau with ours:", best_ours)
    for k, v in summary["differences"].items():
        lo, hi = v["t_interval"]
        print(
            f"{k}: {v['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] {[round(z, 3) for z in v['per_seed']]}"
        )
    print("tau chosen on dev at c=0.5:", best)
    for s in splits:
        print(f"== {s}")
        for c in COVERAGE:
            row = summary[s][str(c)]
            print(
                f"c={c:.2f}",
                "skills",
                row["skills (guidelines + messages, no log)"],
                "mined",
                row["mined practice"],
                "selector",
                row[f"selector tau={best}"],
                "ours",
                row.get("ours: repaired with the log at hand"),
                "selector+ours",
                row.get(f"selector with ours tau={best}"),
            )


if __name__ == "__main__":
    main()
