"""ABCD (Chen et al., NAACL 2021): 10,042 human-human customer-service chats, 55 intents.

https://github.com/asappresearch/abcd (MIT). The conversations, the agent guidelines and the
ontology are downloaded from a pinned commit and must match the SHA-256 recorded here.

ABCD records the buttons agents clicked, in order, and the guidelines they followed. Each
conversation becomes one labelled ticket:

* ``text``: the customer's first turn, joined with the second if the first is a greeting (fewer
  than ``GREETING_WORDS`` words); nothing from the agent is ticket text;
* ``intent``: the subflow, mapped to the 55 ontology subflows (``boots_how_1`` -> ``boots``);
  ``category``: the flow;
* ``dialogue``: the whole conversation, agent actions as log lines;
* ``actions``: the agent's buttons in order, for the procedure check only.

The official files are pooled and split by the frozen stratified protocol. ``guidelines`` renders
the agent guidelines as a policy document; ``tool_catalog`` turns the ontology's buttons into
tools (knowledge-base and FAQ buttons read, the others write).
"""

import gzip
import hashlib
import json
import random
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import httpx

from sslcs.domain.ids import TicketId
from sslcs.domain.layers import EntityType
from sslcs.domain.ticket import Ticket
from sslcs.domain.tools import ToolCatalog, ToolDef, ToolKind, ToolParam
from sslcs.eval.data import LabeledTicket

DATASET: Final = "abcd"
COMMIT: Final = "6b8700ce67c6b37b062dd7a60abc76d7ef832a97"
BASE_URL: Final = f"https://raw.githubusercontent.com/asappresearch/abcd/{COMMIT}/data"
FILES: Final = {
    "abcd_v1.1.json.gz": "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15",
    "guidelines.json": "9264557941df24fe075138a632a2345172971573124a354ccb2ceee2a12e4c2a",
    "ontology.json": "2e1c1d763518ba084ada7f7bc8b54f0b489c81da3b170875cf9340891e06524c",
}
"""File -> expected SHA-256."""
ALIASES: Final = {
    ("order_issue", "status_delivery_date"): "status_delivery_time",
    ("subscription_inquiry", "status_questions"): "status_active",
}
"""Data subflows the ontology does not list -> the ontology subflow they belong to."""
GREETING_WORDS: Final = 5
HOLDOUT_SALT: Final = 7919
"""Offsets the held-out draw from the run's sampling seed (same seed, unrelated draws)."""
CORRUPT_SALT: Final = 104729
"""Offsets the draw of the wrong buttons of corrupted procedures from the run's seed."""
READ_GROUPS: Final = frozenset({"kb_query", "faq_policy"})
"""Ontology button groups that only look things up; ``interaction`` buttons change state."""


class DatasetError(RuntimeError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(directory: Path, *, client: httpx.Client | None = None) -> dict[str, Path]:
    """Fetch the files once; every call verifies them against the pinned checksums."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    http: httpx.Client | None = client
    for name, expected in FILES.items():
        target = directory / name
        if not target.exists():
            http = http or httpx.Client(timeout=300, follow_redirects=True)
            try:
                response = http.get(f"{BASE_URL}/{name}")
            except httpx.HTTPError as exc:
                raise DatasetError(f"could not download ABCD {name}: {exc}") from exc
            if response.status_code != 200:
                raise DatasetError(f"could not download ABCD {name}: HTTP {response.status_code}")
            if _sha256(response.content) != expected:
                raise DatasetError(f"downloaded ABCD {name} does not match the pinned hash")
            partial = target.with_name(target.name + ".part")
            partial.write_bytes(response.content)
            partial.replace(target)
        if _sha256(target.read_bytes()) != expected:
            raise DatasetError(f"{target} does not match the pinned ABCD checksum")
        paths[name] = target
    return paths


def subflow_map(ontology: Mapping[str, Any]) -> dict[str, list[str]]:
    """Flow -> its subflows in the ontology (the 55 intents)."""
    subflows: dict[str, list[str]] = ontology["intents"]["subflows"]
    return {flow: list(names) for flow, names in subflows.items()}


def intent_of(flow: str, subflow: str, subflows: Mapping[str, Sequence[str]]) -> str:
    """The ontology subflow a conversation's (flow, subflow) belongs to: the longest ontology
    name of that flow that the data's name equals or starts with (``boots_how_1`` -> ``boots``),
    or its alias (``ALIASES``)."""
    if (flow, subflow) in ALIASES:
        return ALIASES[flow, subflow]
    candidates = [
        name for name in subflows.get(flow, ()) if subflow == name or subflow.startswith(name + "_")
    ]
    if not candidates:
        raise DatasetError(f"subflow {subflow!r} of flow {flow!r} is not in the ontology")
    return max(candidates, key=len)


def opening_request(turns: Sequence[Sequence[str]]) -> str:
    """The customer's first turn, with their second appended if the first is a greeting."""
    said = [text.strip() for speaker, text in turns if speaker == "customer" and text.strip()]
    if not said:
        return ""
    if len(said[0].split()) < GREETING_WORDS and len(said) > 1:
        return f"{said[0]} {said[1]}"
    return said[0]


def transcript(turns: Sequence[Sequence[str]]) -> str:
    """The whole conversation, one line per turn (agent actions as ``[action]`` lines)."""
    labels = {"customer": "Customer", "agent": "Agent", "action": "[action]"}
    return "\n".join(f"{labels.get(speaker, speaker)}: {text.strip()}" for speaker, text in turns)


def parse(
    conversations: Mapping[str, Sequence[Mapping[str, Any]]], ontology: Mapping[str, Any]
) -> list[LabeledTicket]:
    """Every conversation of every official part, as a labelled ticket (see the module docstring).
    Ticket ids are ``abcd-<convo_id>``; conversations without a customer turn are skipped."""
    subflows = subflow_map(ontology)
    items: list[LabeledTicket] = []
    for part in ("train", "dev", "test"):
        for conversation in conversations.get(part, ()):
            turns: list[list[str]] = conversation["original"]
            text = opening_request(turns)
            if not text:
                continue
            scenario = conversation["scenario"]
            actions = tuple(
                str(turn["targets"][2])
                for turn in conversation["delexed"]
                if turn["speaker"] == "action"
            )
            ticket = Ticket(
                ticket_id=TicketId(f"abcd-{conversation['convo_id']}"),
                text=text,
                channel=DATASET,
            )
            items.append(
                LabeledTicket(
                    ticket=ticket,
                    intent=intent_of(scenario["flow"], scenario["subflow"], subflows),
                    category=scenario["flow"],
                    dialogue=transcript(turns),
                    actions=actions,
                )
            )
    return items


def load(directory: Path, *, client: httpx.Client | None = None) -> list[LabeledTicket]:
    paths = download(directory, client=client)
    with gzip.open(paths["abcd_v1.1.json.gz"], "rt", encoding="utf-8") as handle:
        conversations: dict[str, list[dict[str, Any]]] = json.load(handle)
    ontology: dict[str, Any] = json.loads(paths["ontology.json"].read_text("utf-8"))
    return parse(conversations, ontology)


def official_parts(directory: Path) -> dict[TicketId, str]:
    """Ticket id -> the official part (``train``, ``dev``, ``test``) its conversation is in."""
    paths = download(directory)
    with gzip.open(paths["abcd_v1.1.json.gz"], "rt", encoding="utf-8") as handle:
        conversations: dict[str, list[dict[str, Any]]] = json.load(handle)
    return {
        TicketId(f"abcd-{conversation['convo_id']}"): part
        for part, items in conversations.items()
        for conversation in items
    }


def button_name(label: str) -> str:
    """``Pull up Account`` -> ``pull-up-account`` (the guidelines name buttons by their label)."""
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def guideline_intents(
    guidelines: Mapping[str, Any], ontology: Mapping[str, Any]
) -> dict[tuple[str, str], str]:
    """(flow, subflow) as the guidelines title them -> the intent (ontology subflow) documented
    there. The guidelines list each flow's subflows in the ontology's order (``Product Defect`` /
    ``Initiate Refund`` -> ``refund_initiate``)."""
    subflows = subflow_map(ontology)
    mapping: dict[tuple[str, str], str] = {}
    for flow, content in guidelines.items():
        key = re.sub(r"[^a-z0-9]+", "_", flow.lower()).strip("_")
        titles = list(content.get("subflows", {}))
        if len(subflows.get(key, ())) != len(titles):
            raise DatasetError(f"guidelines flow {flow!r} does not match the ontology")
        mapping.update(
            {(flow, title): intent for title, intent in zip(titles, subflows[key], strict=True)}
        )
    return mapping


def held_out_intents(intents: Sequence[str], fraction: float, seed: int) -> frozenset[str]:
    """The intents whose documented procedure is removed: a seeded share ``fraction`` of them,
    drawn from the sorted list, so the set depends on the seed and the fraction only."""
    if not 0 < fraction < 1:
        raise ValueError("the held-out fraction must be strictly between 0 and 1")
    ordered = sorted(set(intents))
    return frozenset(
        random.Random(HOLDOUT_SALT + seed).sample(ordered, round(fraction * len(ordered)))
    )


def render_guidelines(
    guidelines: Mapping[str, Any], hidden: Collection[tuple[str, str]] = ()
) -> str:
    """The agent guidelines as a Markdown policy document (flows, subflows, their steps).
    ``hidden``: (flow, subflow) whose instructions and steps are left out; only the title stays,
    as for a request type an organisation knows of but has not documented."""
    lines = ["# Agent guidelines", ""]
    for flow, content in guidelines.items():
        lines += [f"## {flow}: {content.get('description', '')}".rstrip(": "), ""]
        for subflow, detail in content.get("subflows", {}).items():
            lines += [f"### {subflow}", ""]
            if (flow, subflow) in hidden:
                continue
            lines += [f"{text}" for text in detail.get("instructions", [])]
            for number, action in enumerate(detail.get("actions", []), start=1):
                button = action.get("button") or ""
                head = f"[{button_name(button)}] " if button else ""
                lines.append(f"{number}. {head}{action.get('text', '').strip()}")
                lines += [f"   - {sub.strip()}" for sub in action.get("subtext", [])]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def corrupt_guidelines(
    guidelines: Mapping[str, Any],
    targets: Collection[tuple[str, str]],
    seed: int,
    *,
    valid: Collection[str] = (),
) -> dict[str, Any]:
    """A copy of the guidelines in which each target (flow, subflow) has gone stale: one step
    names a wrong button, and an obsolete step with another wrong button is inserted. Wrong buttons
    are drawn (seeded) from the same flow's other subflows, else from all guidelines; with
    ``valid``, only buttons whose ``button_name`` is in it."""
    copied: dict[str, Any] = json.loads(json.dumps(guidelines))
    rng = random.Random(CORRUPT_SALT + seed)

    def buttons(subflows: Mapping[str, Any]) -> list[str]:
        return sorted(
            {
                str(action["button"])
                for detail in subflows.values()
                for action in detail.get("actions", [])
                if action.get("button")
                and (not valid or button_name(str(action["button"])) in valid)
            }
        )

    every = buttons({f"{f}/{s}": d for f, c in copied.items() for s, d in c["subflows"].items()})
    for flow, content in copied.items():
        for subflow, detail in content.get("subflows", {}).items():
            if (flow, subflow) not in targets:
                continue
            actions: list[dict[str, Any]] = detail.setdefault("actions", [])
            own = {str(a["button"]) for a in actions if a.get("button")}
            nearby = [b for b in buttons(content["subflows"]) if b not in own]
            pool = nearby if len(nearby) >= 2 else [b for b in every if b not in own]
            if not pool:
                continue
            wrong = rng.sample(pool, 2) if len(pool) >= 2 else [pool[0], pool[0]]
            with_button = [a for a in actions if a.get("button")]
            if with_button:
                step = rng.choice(with_button)
                old = str(step["button"])
                step["button"] = wrong[0]
                step["text"] = str(step.get("text", "")).replace(old, wrong[0])
                step["subtext"] = [str(s).replace(old, wrong[0]) for s in step.get("subtext", [])]
            obsolete: dict[str, Any] = {
                "button": wrong[1],
                "text": f"Use [{wrong[1]}] for this request.",
                "subtext": [],
            }
            actions.insert(rng.randrange(len(actions) + 1), obsolete)
    return copied


def guidelines(
    directory: Path,
    *,
    holdout: float = 0.0,
    seed: int = 0,
    corrupt: float = 0.0,
    client: httpx.Client | None = None,
) -> str:
    """The rendered guidelines; with ``holdout``, the procedures of ``held_out(...)`` removed;
    with ``corrupt``, those of ``held_out(directory, corrupt, seed)`` made wrong
    (``corrupt_guidelines``)."""
    if holdout and corrupt:
        raise ValueError("a holdout and a corruption of the guidelines cannot be combined")
    paths = download(directory, client=client)
    data: dict[str, Any] = json.loads(paths["guidelines.json"].read_text("utf-8"))
    if not (holdout or corrupt):
        return render_guidelines(data)
    mapping = guideline_intents(data, json.loads(paths["ontology.json"].read_text("utf-8")))
    chosen = held_out_intents(list(mapping.values()), holdout or corrupt, seed)
    pairs = [pair for pair, intent in mapping.items() if intent in chosen]
    if corrupt:
        ontology = json.loads(paths["ontology.json"].read_text("utf-8"))
        valid = {name for group in ontology["actions"].values() for name in group}
        return render_guidelines(corrupt_guidelines(data, pairs, seed, valid=valid))
    return render_guidelines(data, pairs)


def held_out(
    directory: Path, holdout: float, seed: int, *, client: httpx.Client | None = None
) -> frozenset[str]:
    """The intents whose procedure ``guidelines(directory, holdout=..., seed=...)`` removes."""
    paths = download(directory, client=client)
    mapping = guideline_intents(
        json.loads(paths["guidelines.json"].read_text("utf-8")),
        json.loads(paths["ontology.json"].read_text("utf-8")),
    )
    return held_out_intents(list(mapping.values()), holdout, seed)


def catalog_from_ontology(ontology: Mapping[str, Any]) -> ToolCatalog:
    """One tool per button; its slots become optional string parameters."""
    tools: list[ToolDef] = []
    for group, buttons in ontology["actions"].items():
        for name, slots in buttons.items():
            kind = ToolKind.READ if group in READ_GROUPS else ToolKind.WRITE
            tools.append(
                ToolDef(
                    name=name,
                    description=f"The agent's '{name}' button ({group.replace('_', ' ')}).",
                    kind=kind,
                    parameters=tuple(
                        ToolParam(
                            name=slot,
                            type=EntityType.STRING,
                            description=slot.replace("_", " "),
                            required=False,
                        )
                        for slot in slots
                    ),
                )
            )
    return ToolCatalog(tools=tuple(tools))


def tool_catalog(directory: Path, *, client: httpx.Client | None = None) -> ToolCatalog:
    paths = download(directory, client=client)
    return catalog_from_ontology(json.loads(paths["ontology.json"].read_text("utf-8")))
