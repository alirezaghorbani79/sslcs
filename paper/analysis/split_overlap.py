"""How ABCD's official split and ours cross, and what the teacher of the official runs read.

    .venv/bin/python paper/analysis/split_overlap.py

Our split of ABCD is not the official one, on which other libraries (runs/induction/abcdo-*) were
induced, repaired and scored. This counts the conversations of each part of our split by official
part, and those of our parts whose opening message was in the sample of an official-split induction.
The repairs there may have shown the teacher more, as counterexamples; those are not counted.
The new conversations of confirm.py are counted there. Writes paper/analysis/out/split_overlap.json.
"""

import json
from collections import Counter
from pathlib import Path

from shared import OUT

from sslcs.adapters.datasets import abcd, registry
from sslcs.config import Settings
from sslcs.induce import RunConfig, choose_tickets

PARTS = ("build", "dev", "test")


def main() -> None:
    settings = Settings()
    ours = {
        part: {i.ticket.ticket_id for i in getattr(registry.load("abcd", settings).splits, part)}
        for part in PARTS
    }
    official = registry.load("abcd-official", settings).splits
    part_of = abcd.official_parts(registry.data_dir("abcd", settings))
    read: set = set()
    configs = sorted(Path("runs/induction").glob("abcdo-*/config.json"))
    for path in configs:
        config = RunConfig.model_validate_json(path.read_text())
        sample, _ = choose_tickets(official, config.n, config.gap_pool, config.seed)
        read |= {i.ticket.ticket_id for i in sample}
    out = {
        "official runs": [p.parent.name for p in configs],
        "official part of our conversations": {
            part: dict(Counter(part_of[t] for t in found)) for part, found in ours.items()
        },
        "read by the teacher of the official runs": {"all": len(read)}
        | {part: len(read & found) for part, found in ours.items()},
    }
    (OUT / "split_overlap.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
