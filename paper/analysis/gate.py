"""What the policy gate refused when the guidelines were wrong.

    .venv/bin/python paper/analysis/gate.py

For every deviation the teacher refused in the wrong-guidelines repairs (both passes, seeds 0-2),
the action it concerns is compared with that seed's corruption. A refused forced extra step whose
action is an injected wrong button means the gate kept a step only the wrong documentation demands;
a refused missing step whose action is a documented button the corruption replaced means the gate
blocked the agents' correct practice.

Writes paper/analysis/out/gate.json.
"""

import json
import re
from pathlib import Path

from sslcs.adapters.datasets import abcd

RUNS = Path("runs/induction")
DATA = Path("data/abcd")


def corruption(seed: int) -> tuple[set[str], set[str]]:
    """(injected wrong buttons, documented buttons that were replaced) at a seed."""
    g = json.loads((DATA / "guidelines.json").read_text())
    o = json.loads((DATA / "ontology.json").read_text())
    valid = {n for group in o["actions"].values() for n in group}
    mapping = abcd.guideline_intents(g, o)
    chosen = abcd.held_out_intents(list(mapping.values()), 0.5, seed)
    pairs = [p for p, i in mapping.items() if i in chosen]
    c = abcd.corrupt_guidelines(g, pairs, seed, valid=valid)
    injected, replaced = set(), set()
    for flow, subflow in pairs:
        before = [a.get("button") for a in g[flow]["subflows"][subflow].get("actions", [])]
        after = [a.get("button") for a in c[flow]["subflows"][subflow].get("actions", [])]
        injected |= {abcd.button_name(b) for b in after if b and b not in before}
        replaced |= {abcd.button_name(b) for b in before if b and b not in after}
    return injected, replaced


def main() -> None:
    rows = []
    for seed in (0, 1, 2):
        injected, replaced = corruption(seed)
        for stage in ("repair", "repair-xrepair"):
            report = json.loads(
                (RUNS / f"abcd-guided-c50-{stage}-n200-s{seed}/repair.json").read_text()
            )
            for outcome in report["outcomes"]:
                for text in outcome.get("refused") or []:
                    tools = re.findall(r"`([^`]+)`", text)
                    tool = tools[1] if len(tools) > 1 else (tools[0] if tools else "")
                    kind = "extra" if "always uses" in text else "missing"
                    if kind == "extra":
                        verdict = (
                            "kept an injected wrong step"
                            if tool in injected
                            else "kept a documented step"
                        )
                    else:
                        verdict = (
                            "blocked a replaced correct step"
                            if tool in replaced
                            else "blocked an undocumented step"
                        )
                    rows.append(
                        {
                            "seed": seed,
                            "pass": stage,
                            "skill": outcome["skill_id"],
                            "kind": kind,
                            "action": tool,
                            "verdict": verdict,
                            "reason": text[:300],
                        }
                    )
    summary: dict[str, int] = {}
    for r in rows:
        summary[f"{r['pass']}: {r['verdict']}"] = summary.get(f"{r['pass']}: {r['verdict']}", 0) + 1
    Path("paper/analysis/out/gate.json").write_text(
        json.dumps({"summary": summary, "refusals": rows}, indent=2)
    )
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(
            r["seed"], r["pass"], r["kind"], r["action"], "|", r["verdict"], "|", r["reason"][:230]
        )


if __name__ == "__main__":
    main()
