"""The one-path reader on the mined library.

    .venv/bin/python paper/analysis/mined_reader.py --seed 0 [--per-group 8]

The mined library of a seed (k-means groups of the 1,200 logged opening messages, every action
sequence a group shows, or its --per-group most frequent ones) is shown to the same reader with the
same instructions as the skills: each group as a numbered procedure, described by three of its
logged requests, with its numbered paths. The reader reads each of the 1,000 dev conversations
without the action turns and chooses one path, scored by exact match.

Writes paper/analysis/out/mined_reader[-m<per-group>]-s<seed>.json.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import registry
from sslcs.adapters.embed.caching import CachingEmbedder
from sslcs.config import Settings
from sslcs.induce import RunConfig, choose_tickets
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces
from sslcs.wiring import build_route_embedder, build_teacher
from sslcs.workflow import SKILLS_SYSTEM, Reader, _parallel

RUNS = Path("runs/induction")
READER = "claude-haiku-4-5-20251001"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-group", type=int, help="keep the most frequent paths only")
    args = parser.parse_args()
    suffix = f"-m{args.per_group}" if args.per_group else ""
    settings = Settings()
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    emb = CachingEmbedder(build_route_embedder(V2_EMBED))
    cfg = RunConfig.model_validate_json(
        (RUNS / f"abcd-guided-n200-s{args.seed}/config.json").read_text()
    )
    read, _ = choose_tickets(corpus.splits, cfg.n, cfg.gap_pool, cfg.seed)
    logged = [by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, cfg.seed)]
    pool = [i for i in {i.ticket.ticket_id: i for i in [*read, *logged]}.values() if i.actions]
    k = len(load_library(RUNS / f"abcd-guided-n200-s{args.seed}").active())
    vec = np.asarray(emb.embed_documents([i.ticket.text for i in pool]), dtype=np.float64)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    km = KMeans(n_clusters=k, n_init=10, random_state=args.seed).fit(vec)
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(km.labels_):
        groups[int(label)].append(index)
    table: dict[str, tuple[str, ...]] = {}
    blocks = []
    for n, (label, members) in enumerate(sorted(groups.items()), 1):
        centre = km.cluster_centers_[label]
        typical = sorted(members, key=lambda i: -float(vec[i] @ centre))[:3]
        lines = [
            f"Procedure {n}: requests like "
            + " / ".join(f'"{pool[i].ticket.text}"' for i in typical)
        ]
        counts = Counter(pool[i].actions for i in members)
        for j, (seq, _) in enumerate(counts.most_common(args.per_group), 1):
            table[f"P{n}.{j}"] = seq
            lines.append(f"  P{n}.{j}: {' -> '.join(seq)}")
        blocks.append("\n".join(lines))
    system = f"{SKILLS_SYSTEM}\n\n" + "\n\n".join(blocks)
    evaluation = [i for i in corpus.splits.dev if i.actions][: args.limit]
    teacher = build_teacher(settings.model_copy(update={"teacher_model": READER}))
    reader = Reader(teacher, "skills", system, table)
    predicted = _parallel(
        [lambda item=item: reader.predict(item) for item in evaluation], args.workers
    )
    listed = set(table.values())
    exact = [p == i.actions for p, i in zip(predicted, evaluation, strict=True)]
    result = {
        "seed": args.seed,
        "paths": len(table),
        "exact": sum(exact) / len(exact),
        "ceiling": sum(i.actions in listed for i in evaluation) / len(evaluation),
        "picked_when_listed": sum(
            e for e, i in zip(exact, evaluation, strict=True) if i.actions in listed
        )
        / max(sum(i.actions in listed for i in evaluation), 1),
        "cost_usd": round(
            sum(u.total_usage.cost_usd or 0.0 for u in teacher.meter.summary().values()), 2
        ),
    }
    Path(f"paper/analysis/out/mined_reader{suffix}-s{args.seed}.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)


if __name__ == "__main__":
    main()
