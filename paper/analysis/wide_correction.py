"""Holm's correction over the leads of the skills over mining and over retrieval together.

    .venv/bin/python paper/analysis/wide_correction.py

``source_worth.py`` corrects the leads over mining only. A review asked for one family that also
holds the leads over retrieval with as many paths: both Sonnet libraries (messages + guidelines;
guidelines only) with the log, against both methods, at eleven log sizes and three shares of logged
types, on complete and exact (112 comparisons per split). Reads out/source_worth.json; writes
paper/analysis/out/wide_correction.json.
"""

import json

from repair_effects import holm
from shared import MEASURES, OUT, show
from source_worth import SHARES, SIZES

LIBRARIES = ("messages + guidelines", "guidelines only")
CELLS = [f"{n} conversations" for n in SIZES] + [f"{s:.0%} of types" for s in SHARES]


def main() -> None:
    saved = json.loads((OUT / "source_worth.json").read_text())
    out: dict = {}
    for split in ("dev", "test"):
        names = [
            f"{cell}: {library} - {other}, {m}"
            for library in LIBRARIES
            for other in ("mined", f"retrieved, as many paths as {library}")
            for cell in CELLS
            for m in MEASURES
        ]
        leads = {name: saved[split]["leads"][name] for name in names}
        for name, p in holm({k: d["p"] for k, d in leads.items()}).items():
            leads[name] = leads[name] | {"p_holm": p}
        out[split] = leads
        print(split, len(leads))
        for name, d in leads.items():
            print(show(name, d) + f" holm={d['p_holm']:.4f}")
    (OUT / "wide_correction.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
