"""Process discovery on the logs: directly-follows graphs and the Inductive Miner.

    uv run --with pm4py python paper/analysis/process_discovery.py

pm4py (AGPL) is needed for this analysis only and is not a dependency of the project. The logs are
those of the mined paths (the 200 messages a library reads and the repair's 1,000 conversations)
in the same k-means groups of opening messages (k = the unrepaired library's number of skills); one
model is discovered per group and a request is routed to its group as before. Models: the
directly-follows graph (DFG) with every arc or with the arcs seen in at least 5 % of the group's
conversations, and the Inductive Miner (IM) with noise threshold 0 or 0.2.

Every model, every mined path set and every skill library is read as an automaton over actions and
scored on the dev conversations: *complete* and *exact* as in the paper, and *precision*, the
escaping-edges measure of process mining: over the prefixes of the conversations a model can replay,
the actions (or the end) that follow the prefix in the conversations routed to it as a share of
those the model allows there. *Allowed* is the mean number of next steps the model allows at a
prefix. Exact is the share of conversations that fit the model perfectly (its fitness). Seeds 0-2.

Writes paper/analysis/out/process_discovery.json.
"""

import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pm4py
from automata import END, Dfg, Path, Trie, evaluate
from pm4py.objects.process_tree.obj import Operator
from shared import OUT, RUNS, Bench, Run
from sklearn.cluster import KMeans

from sslcs.application.induction.trace_repair import graphs_of
from sslcs.application.routing import Router, RoutingUnit
from sslcs.eval.data import tickets
from sslcs.induce import choose_tickets
from sslcs.reroute import load_library
from sslcs.routing_setups import V2_EMBED


class Tree:
    """The Inductive Miner's process tree. Every action labels one leaf, so a sequence splits over
    the children by their actions and its membership is decided by recursion."""

    def __init__(self, log: Sequence[Path], noise: float) -> None:
        rows = [
            {"case:concept:name": str(i), "concept:name": a, "time:timestamp": j}
            for i, path in enumerate(log)
            for j, a in enumerate(path)
        ]
        frame = pd.DataFrame(rows)
        frame["time:timestamp"] = pd.to_datetime(frame["time:timestamp"], unit="s", utc=True)
        self.root = pm4py.discover_process_tree_inductive(frame, noise_threshold=noise)
        self.actions: dict[int, frozenset[str]] = {}
        self._label(self.root)
        self.cache: dict = {}

    def _label(self, node) -> frozenset[str]:
        found = [node.label] if node.label else []
        for child in node.children:
            found += self._label(child)
        assert len(found) == len(set(found))  # every action labels one leaf
        self.actions[id(node)] = frozenset(found)
        return self.actions[id(node)]

    def _parts(self, node, seq: Path) -> list[Path]:
        return [tuple(a for a in seq if a in self.actions[id(c)]) for c in node.children]

    def _is(self, mode: str, node, seq: Path) -> bool:
        """``seq`` is a run of ``node`` (run), the start of one (prefix), or inside one (within)."""
        key = (mode, id(node), seq)
        if key not in self.cache:
            self.cache[key] = set(seq) <= self.actions[id(node)] and self._decide(mode, node, seq)
        return self.cache[key]

    def _decide(self, mode: str, node, seq: Path) -> bool:
        if node.operator is None:
            return seq == ((node.label,) if node.label else ()) or (mode != "run" and not seq)
        kind, parts = node.operator, self._parts(node, seq)
        pairs = list(zip(node.children, parts, strict=True))
        if kind == Operator.XOR:
            return any(self._is(mode, c, seq) for c in node.children)
        if kind == Operator.PARALLEL:
            return all(self._is(mode, c, p) for c, p in pairs)
        if kind == Operator.SEQUENCE:
            if tuple(a for p in parts for a in p) != seq:
                return False
            if mode != "prefix":
                return all(self._is(mode, c, p) for c, p in pairs)
            return any(
                all(self._is("run", c, p) for c, p in pairs[:k])
                and self._is("prefix", *pairs[k])
                and not any(p for _, p in pairs[k + 1 :])
                for k in range(len(pairs))
            )
        assert kind == Operator.LOOP
        return mode == "within" or self._loop(mode, node, seq)

    def _loop(self, mode: str, node, seq: Path) -> bool:
        body, *redo = node.children
        seen, stack = set(), [(0, True)]  # (position, whether the body comes next)
        while stack:
            i, in_body = stack.pop()
            if (i, in_body) in seen:
                continue
            seen.add((i, in_body))
            children = [body] if in_body else redo
            if mode == "prefix" and any(self._is("prefix", c, seq[i:]) for c in children):
                return True
            for j in range(i, len(seq) + 1):
                if any(self._is("run", c, seq[i:j]) for c in children):
                    if in_body and j == len(seq):
                        return True
                    stack.append((j, not in_body))
        return False

    def complete(self, path: Path) -> bool:
        return self._is("within", self.root, path)

    def allowed(self, path: Path) -> list[set[str]]:
        found = []
        for i in range(len(path) + 1):
            prefix = path[:i]
            if not self._is("prefix", self.root, prefix):
                break
            steps = {
                a
                for a in self.actions[id(self.root)]
                if self._is("prefix", self.root, (*prefix, a))
            }
            found.append(steps | ({END} if self._is("run", self.root, prefix) else set()))
        return found


def main() -> None:
    bench = Bench()
    items = bench.splits["dev"]
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for seed in (0, 1, 2):
        run = Run(bench, f"abcd-guided-n200-s{seed}")
        config = run.config
        read, _ = choose_tickets(bench.corpus.splits, config.n, config.gap_pool, config.seed)
        logged = [bench.by_id[t.ticket.ticket_id] for t in run.traces]
        pool = [i for i in {i.ticket.ticket_id: i for i in [*read, *logged]}.values() if i.actions]
        vectors = np.asarray(
            bench.embedder.embed_documents([i.ticket.text for i in pool]), dtype=np.float64
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        k = len(run.skills)
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(vectors)
        groups = defaultdict(list)
        for item, label in zip(pool, labels, strict=True):
            groups[f"k{label}"].append(item)
        units = [
            RoutingUnit(unit_id=g, texts=tuple(i.ticket.text for i in v)) for g, v in groups.items()
        ]
        routes = [
            r.top.unit_id if r.top else ""
            for r in Router(units, bench.embedder, V2_EMBED.router).route(tickets(items))
        ]
        logs = {g: [i.actions for i in v] for g, v in groups.items()}
        for name, build in {
            "mined paths, all": Trie,
            "mined paths, 8 per group": lambda log: Trie(p for p, _ in Counter(log).most_common(8)),
            "DFG, all arcs": lambda log: Dfg(log, 0.0),
            "DFG, arcs in 5% of conversations": lambda log: Dfg(log, 0.05),
            "Inductive Miner, no noise filter": lambda log: Tree(log, 0.0),
            "Inductive Miner, noise 0.2": lambda log: Tree(log, 0.2),
        }.items():
            models = {g: build(log) for g, log in logs.items()}
            rows[name].append(evaluate(models, routes, items))
            print(seed, name, rows[name][-1], flush=True)
        for label, base in (
            ("guidelines only", "guidelines"),
            ("messages + guidelines", "guided"),
            ("placement", "place-real"),
        ):
            for name, suffix in (
                ("skills", ""),
                ("repaired skills", "-repair"),
                ("repaired skills + extra-step", "-repair-xrepair"),
            ):
                run_name = f"abcd-{base}{suffix}-n200-s{seed}"
                skills = {str(s.skill_id): s for s in load_library(RUNS / run_name).active()}
                saved = json.loads((RUNS / run_name / "procedures-v2-embed.json").read_text())
                routed = {t["task_id"]: (t["routed"] or [""])[0] for t in saved["tasks"]}
                models = {
                    sid: Trie(g.walks(limit=1000))
                    for sid, g in graphs_of(list(skills.values())).items()
                }
                row = evaluate(models, [routed[i.ticket.ticket_id] for i in items], items)
                rows[f"{name}, {label}"].append(row)
                print(seed, name, label, row, flush=True)
    result = {name: {m: statistics.mean(r[m] for r in v) for m in v[0]} for name, v in rows.items()}
    (OUT / "process_discovery.json").write_text(json.dumps(result, indent=2))
    for name, r in result.items():
        print(f"{name:45s}", {m: round(x, 3) for m, x in r.items()})


if __name__ == "__main__":
    main()
