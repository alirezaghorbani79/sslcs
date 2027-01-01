"""The documented sequence per request type as a baseline, without a language model.

    .venv/bin/python paper/analysis/documented_baseline.py

ABCD ships ``kb.json``, one button sequence per request type. Each evaluation request is routed to
a request type and that single sequence is its procedure. Routing: the type's name only (no label),
or labeled messages of each type, the 200 messages a library reads or those plus the 1,000 repair
conversations, each also with all the guidelines say about the type. The unrepaired and repaired
libraries are listed as saved. The oracle gives each request its own
gold type. Seeds 0-5, dev and test.

Writes paper/analysis/out/documented_baseline.json.
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from documented_log_baseline import guideline_texts
from shared import LIBRARIES, MEASURES, OUT, Bench, interval, saved, score, show

from sslcs.application.routing import Router, RoutingUnit
from sslcs.eval.data import tickets
from sslcs.eval.procedure_match import FixedProcedure
from sslcs.induce import RunConfig, choose_tickets
from sslcs.routing_setups import V2_EMBED
from sslcs.trace_repair import load_traces

RUNS = Path("runs/induction")


def main() -> None:
    bench = Bench()
    kb = json.loads(Path("data/abcd/kb.json").read_text())
    graphs = {k: FixedProcedure(tuple(v)) for k, v in kb.items()}
    guide = guideline_texts()["guideline"]
    result = {}
    for split, items in bench.splits.items():

        def routed(units, items=items):
            router = Router(units, bench.embedder, V2_EMBED.router)
            return score([r.top.unit_id for r in router.route(tickets(items))], graphs, items)

        titles = [RoutingUnit(unit_id=k, texts=(k.replace("_", " "),)) for k in kb]
        rows: dict[str, list] = defaultdict(list)
        for s in range(6):
            config = RunConfig.model_validate_json(
                (RUNS / f"abcd-guided-n200-s{s}/config.json").read_text()
            )
            read, _ = choose_tickets(bench.corpus.splits, config.n, config.gap_pool, config.seed)
            traces = [
                bench.by_id[t.ticket.ticket_id]
                for t in load_traces(bench.corpus, 1000, config.seed)
            ]
            rows["documented, titles only"].append(routed(titles))
            for name, pool in (("no", []), ("200", read), ("1,200", [*read, *traces])):
                texts = defaultdict(list)
                for item in {i.ticket.ticket_id: i for i in pool}.values():
                    texts[item.intent].append(item.ticket.text)
                units = [
                    RoutingUnit(
                        unit_id=k, texts=tuple(dict.fromkeys([k.replace("_", " "), *texts[k]]))
                    )
                    for k in kb
                ]
                if pool:
                    rows[f"documented, {name} labeled messages"].append(routed(units))
                rows[f"documented, guideline text, {name} labeled messages"].append(
                    routed(
                        [
                            RoutingUnit(
                                unit_id=u.unit_id,
                                texts=tuple(dict.fromkeys((*u.texts, *guide[u.unit_id]))),
                            )
                            for u in units
                        ]
                    )
                )
            rows["documented, gold request type (oracle)"].append(
                score([i.intent for i in items], graphs, items)
            )
            for label, base in LIBRARIES.items():
                rows[f"skills, {label}"].append(saved(f"abcd-{base}-n200-s{s}", split))
                rows[f"repaired skills, {label}"].append(
                    saved(f"abcd-{base}-repair-n200-s{s}", split)
                )
        contrasts = {
            f"{a} - {b}, {m}": interval(
                [x[j] - y[j] for x, y in zip(rows[a], rows[b], strict=True)]
            )
            for a in rows
            if "skills" in a
            for b in rows
            if b.startswith("documented") and "oracle" not in b
            for j, m in enumerate(MEASURES)
        }
        result[split] = {
            "means": {
                k: [statistics.mean(x[j] for x in v) for j in (0, 1)] for k, v in rows.items()
            },
            "contrasts": contrasts,
        }
    (OUT / "documented_baseline.json").write_text(json.dumps(result, indent=2))
    for split, r in result.items():
        print("==", split)
        for n, (c, e) in r["means"].items():
            print(f"  {n:45s} {c:.3f} / {e:.3f}")
        for n, d in r["contrasts"].items():
            print(show(n, d))


if __name__ == "__main__":
    main()
