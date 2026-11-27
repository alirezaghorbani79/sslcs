"""Compliance with the written guidelines, and the long tail of rarely logged request types.

    .venv/bin/python paper/analysis/compliance.py

Compliance: for each request type (intent) the guidelines document a button sequence. A recorded
sequence is compliant if, before each consequential action it takes (refund, purchase, order or
account update, new password, promo code) that is documented for its request type, it has taken
every check the guidelines place before that action (pull up the account, verify identity, validate
the purchase, look up membership, shipping or subscription status, ask the oracle). Each library's
exact reproductions of dev conversations are split into compliant and non-compliant ones.

Long tail: dev conversations whose request type is among the least frequent half in the 1,200
conversations a library and its repair saw (200 read + 1,000 traces).

Writes paper/analysis/out/compliance.json.
"""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from sslcs.adapters.datasets import abcd, registry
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
RENAME = {
    "notify-internal-team": "notify-team",
    "membership-privileges": "membership",
    "enter-detail": "enter-details",
    "select-answer": "select-faq",
    "boots": "search-boots",
    "shirt": "search-shirt",
    "jeans": "search-jeans",
    "jacket": "search-jacket",
    "pricing": "search-pricing",
    "timing": "search-timing",
    "policy": "search-policy",
}
CONSEQUENTIAL = {
    "offer-refund",
    "make-purchase",
    "update-order",
    "update-account",
    "make-password",
    "promo-code",
}
CHECKS = {
    "pull-up-account",
    "verify-identity",
    "validate-purchase",
    "membership",
    "ask-the-oracle",
    "shipping-status",
    "subscription-status",
}


def documented() -> dict[str, list[str]]:
    g = json.loads(Path("data/abcd/guidelines.json").read_text())
    o = json.loads(Path("data/abcd/ontology.json").read_text())
    out = {}
    for (flow, sub), intent in abcd.guideline_intents(g, o).items():
        seq = [
            abcd.button_name(a["button"])
            for a in g[flow]["subflows"][sub].get("actions", [])
            if a.get("button")
        ]
        out[intent] = [RENAME.get(b, b) for b in seq if b not in ("n-a", "end-conversation")]
    return out


def compliant(actions: tuple[str, ...], doc: list[str]) -> bool:
    for i, action in enumerate(actions):
        if action in CONSEQUENTIAL and action in doc and actions.index(action) == i:
            required = {b for b in doc[: doc.index(action)] if b in CHECKS}
            if not required <= set(actions[:i]):
                return False
    return True


class Union:
    def __init__(self, sequences):
        self.procedures = [FixedProcedure(s) for s in sequences]

    def tools(self):
        return frozenset().union(*(p.tools() for p in self.procedures))

    def reach(self, gold, start=0):
        return max(p.reach(gold, start) for p in self.procedures)

    def ends(self, gold, start=0):
        return frozenset().union(*(p.ends(gold, start) for p in self.procedures))


def main() -> None:
    settings = Settings()
    corpus = registry.load("abcd", settings)
    by_id = {i.ticket.ticket_id: i for i in corpus.items}
    docs = documented()
    dev = [i for i in corpus.splits.dev if i.actions]
    ok = {i.ticket.ticket_id: compliant(i.actions, docs.get(i.intent, [])) for i in dev}
    embedder = CachingEmbedder(build_route_embedder(V2_EMBED))
    rows: dict[str, list[dict]] = defaultdict(list)

    def record(name, exact_ids, complete_ids, tail_ids):
        n = len(dev)
        rows[name].append(
            {
                "exact": len(exact_ids) / n,
                "exact_compliant": sum(ok[t] for t in exact_ids) / n,
                "exact_noncompliant": sum(not ok[t] for t in exact_ids) / n,
                "noncompliant_share_of_exact": sum(not ok[t] for t in exact_ids)
                / max(len(exact_ids), 1),
                "tail_complete": len(complete_ids & tail_ids) / max(len(tail_ids), 1),
                "tail_exact": len(exact_ids & tail_ids) / max(len(tail_ids), 1),
            }
        )

    for seed in (0, 1, 2):
        config = RunConfig.model_validate_json(
            (RUNS / f"abcd-guided-n200-s{seed}/config.json").read_text()
        )
        read, _ = choose_tickets(corpus.splits, config.n, config.gap_pool, config.seed)
        pool = [
            i
            for i in {
                i.ticket.ticket_id: i
                for i in [
                    *read,
                    *(by_id[t.ticket.ticket_id] for t in load_traces(corpus, 1000, config.seed)),
                ]
            }.values()
            if i.actions
        ]
        freq = Counter(i.intent for i in pool)
        intents = sorted({i.intent for i in corpus.items}, key=lambda x: (freq[x], x))
        tail = set(intents[: len(intents) // 2])
        tail_ids = {i.ticket.ticket_id for i in dev if i.intent in tail}
        for label, run in (
            ("ours, messages + guidelines", f"abcd-guided-n200-s{seed}"),
            ("ours, repaired", f"abcd-guided-repair-n200-s{seed}"),
            ("ours, repaired + extra-step", f"abcd-guided-repair-xrepair-n200-s{seed}"),
        ):
            tasks = json.loads((RUNS / run / "procedures-v2-embed.json").read_text())["tasks"]
            record(
                label,
                {t["task_id"] for t in tasks if t["exact"]},
                {t["task_id"] for t in tasks if t["ordered"] == len(t["writes"])},
                tail_ids,
            )
        k = len(load_library(RUNS / f"abcd-guided-n200-s{seed}").active())
        vectors = np.asarray(
            embedder.embed_documents([i.ticket.text for i in pool]), dtype=np.float64
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vectors)
        groups = defaultdict(list)
        for item, lab in zip(pool, labels, strict=True):
            groups[f"k{lab}"].append(item)
        units = [
            RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in items))
            for g, items in groups.items()
        ]
        routes = [
            r.top.unit_id if r.top else ""
            for r in Router(units, embedder, V2_EMBED.router).route(tickets(dev))
        ]
        for m in (8, None):
            graphs = {
                g: Union([s for s, _ in Counter(i.actions for i in items).most_common(m)])
                for g, items in groups.items()
            }
            matches = [
                match_task(
                    GoldTask(
                        task_id=i.ticket.ticket_id,
                        requests=(i.ticket.text,),
                        writes=i.actions,
                        reads=(),
                    ),
                    [r],
                    graphs,
                )
                for i, r in zip(dev, routes, strict=True)
                if r in graphs
            ]
            record(
                f"trace mining, {'8 paths per group' if m else 'all sequences'}",
                {x.task_id for x in matches if x.exact},
                {x.task_id for x in matches if x.complete},
                tail_ids,
            )
    result = {
        "dev_compliant_share": statistics.mean(ok.values()),
        "libraries": {
            name: {k: statistics.mean(r[k] for r in v) for k in v[0]} for name, v in rows.items()
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "compliance.json").write_text(json.dumps(result, indent=2))
    print("dev conversations compliant:", round(result["dev_compliant_share"], 3))
    for name, v in result["libraries"].items():
        print(f"{name:32s} " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))


if __name__ == "__main__":
    main()
