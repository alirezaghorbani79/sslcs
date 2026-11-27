import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from sslcs.adapters.datasets import abcd, registry
from sslcs.config import Settings
from sslcs.domain.tools import ToolKind

ONTOLOGY: dict[str, Any] = {
    "intents": {
        "flows": ["product_defect", "storewide_query", "subscription_inquiry"],
        "subflows": {
            "product_defect": ["return_size", "return_color"],
            "storewide_query": ["timing"],
            "subscription_inquiry": ["status_active"],
        },
    },
    "actions": {
        "kb_query": {"validate-purchase": ["username", "order_id"]},
        "interaction": {"pull-up-account": ["customer_name"], "notify-team": []},
        "faq_policy": {"search-faq": []},
    },
}
GUIDELINES: dict[str, Any] = {
    "Product Defect": {
        "description": "refunds and returns",
        "subflows": {
            "Return Size": {
                "instructions": ["Ask why the item is returned."],
                "actions": [
                    {"button": "Pull up Account", "text": "Get the full name.", "subtext": []},
                    {"button": "", "text": "Explain the return policy.", "subtext": ["Be kind"]},
                ],
            }
        },
    }
}


def _turn(speaker: str, text: str, action: str | None = None) -> dict[str, Any]:
    return {"speaker": speaker, "text": text, "targets": ["x", "take_action", action, [], -1]}


CONVERSATIONS: dict[str, Any] = {
    "train": [
        {
            "convo_id": 7,
            "scenario": {"flow": "product_defect", "subflow": "return_size"},
            "original": [
                ["agent", "How can I help?"],
                ["customer", "Hi!"],
                ["customer", "I need to return my jeans"],
                ["action", "Account has been pulled up for Ann Lee."],
                ["agent", "Done."],
            ],
            "delexed": [
                _turn("agent", "how can i help?"),
                _turn("customer", "hi!"),
                _turn("action", "account pulled up", "pull-up-account"),
                _turn("action", "notified", "notify-team"),
            ],
        }
    ],
    "dev": [
        {
            "convo_id": 8,
            "scenario": {"flow": "storewide_query", "subflow": "timing_4"},
            "original": [["customer", "When do promo codes expire, please tell me?"]],
            "delexed": [_turn("action", "searched", "search-faq")],
        },
        {
            "convo_id": 9,
            "scenario": {"flow": "storewide_query", "subflow": "timing_1"},
            "original": [["agent", "Hello?"]],  # no customer turn: skipped
            "delexed": [],
        },
    ],
    "test": [
        {
            "convo_id": 10,
            "scenario": {"flow": "subscription_inquiry", "subflow": "status_questions"},
            "original": [["customer", "Is my subscription still active?"]],
            "delexed": [],
        }
    ],
}


def _files() -> dict[str, bytes]:
    return {
        "abcd_v1.1.json.gz": gzip.compress(json.dumps(CONVERSATIONS).encode(), mtime=0),
        "guidelines.json": json.dumps(GUIDELINES).encode(),
        "ontology.json": json.dumps(ONTOLOGY).encode(),
    }


def _client(files: dict[str, bytes]) -> tuple[httpx.Client, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, content=files[name]) if name in files else httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in _files().items()}
    monkeypatch.setattr(abcd, "FILES", hashes)


@pytest.mark.usefixtures("pinned")
def test_conversations_become_tickets_of_the_opening_request(tmp_path: Path) -> None:
    client, requests = _client(_files())
    items = abcd.load(tmp_path, client=client)
    assert all(abcd.COMMIT in str(r.url) for r in requests)
    assert [i.ticket.ticket_id for i in items] == ["abcd-7", "abcd-8", "abcd-10"]
    first, faq, aliased = items
    assert first.ticket.text == "Hi! I need to return my jeans"  # a greeting joins the next turn
    assert (first.intent, first.category) == ("return_size", "product_defect")
    assert first.actions == ("pull-up-account", "notify-team")
    assert first.dialogue.splitlines() == [
        "Agent: How can I help?",
        "Customer: Hi!",
        "Customer: I need to return my jeans",
        "[action]: Account has been pulled up for Ann Lee.",
        "Agent: Done.",
    ]
    assert first.ticket.metadata == {}  # nothing beyond the text travels with the ticket
    assert faq.intent == "timing"  # a numbered variant maps to its ontology subflow
    assert faq.ticket.text == "When do promo codes expire, please tell me?"
    assert aliased.intent == "status_active"
    again, more = _client({})
    assert len(abcd.load(tmp_path, client=again)) == 3  # from disk, verified
    assert more == []


def test_intent_mapping_takes_the_longest_name_and_rejects_unknown_ones() -> None:
    subflows = {"q": ["boots", "boots_how"], "r": ["status"]}
    assert abcd.intent_of("q", "boots_how_2", subflows) == "boots_how"
    assert abcd.intent_of("q", "boots", subflows) == "boots"
    with pytest.raises(abcd.DatasetError, match="not in the ontology"):
        abcd.intent_of("q", "bootstrap", subflows)
    with pytest.raises(abcd.DatasetError, match="not in the ontology"):
        abcd.intent_of("r", "boots", subflows)  # names belong to their flow


def test_opening_request() -> None:
    assert abcd.opening_request([["agent", "hi"]]) == ""
    assert abcd.opening_request([["customer", "Hello"]]) == "Hello"  # nothing to join
    assert abcd.opening_request([["customer", " "], ["customer", "My order is late"]]) == (
        "My order is late"
    )


@pytest.mark.usefixtures("pinned")
def test_guidelines_become_a_policy_document_and_buttons_a_catalog(tmp_path: Path) -> None:
    client, _ = _client(_files())
    text = abcd.guidelines(tmp_path, client=client)
    assert text.splitlines()[:6] == [
        "# Agent guidelines",
        "",
        "## Product Defect: refunds and returns",
        "",
        "### Return Size",
        "",
    ]
    assert "1. [pull-up-account] Get the full name." in text
    assert "2. Explain the return policy.\n   - Be kind" in text
    catalog = abcd.tool_catalog(tmp_path, client=client)
    kinds = {t.name: t.kind for t in catalog.tools}
    assert kinds == {
        "validate-purchase": ToolKind.READ,
        "pull-up-account": ToolKind.WRITE,
        "notify-team": ToolKind.WRITE,
        "search-faq": ToolKind.READ,
    }
    validate = next(t for t in catalog.tools if t.name == "validate-purchase")
    assert [(p.name, p.required) for p in validate.parameters] == [
        ("username", False),
        ("order_id", False),
    ]
    assert abcd.button_name("Pull up Account") == "pull-up-account"


@pytest.mark.usefixtures("pinned")
def test_tampered_or_failed_downloads_are_rejected(tmp_path: Path) -> None:
    files = _files()
    bad, _ = _client({**files, "ontology.json": b"{}"})
    with pytest.raises(abcd.DatasetError, match="does not match the pinned hash"):
        abcd.download(tmp_path / "a", client=bad)
    missing, _ = _client({k: v for k, v in files.items() if k != "guidelines.json"})
    with pytest.raises(abcd.DatasetError, match="HTTP 404"):
        abcd.download(tmp_path / "b", client=missing)
    good, _ = _client(files)
    abcd.download(tmp_path / "c", client=good)
    (tmp_path / "c" / "ontology.json").write_text("changed")
    with pytest.raises(abcd.DatasetError, match="pinned ABCD checksum"):
        abcd.download(tmp_path / "c", client=good)

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    with pytest.raises(abcd.DatasetError, match="could not download"):
        abcd.download(tmp_path / "d", client=httpx.Client(transport=httpx.MockTransport(broken)))


def test_abcd_is_a_registered_corpus() -> None:
    assert "abcd" in registry.NAMES


FULL_GUIDELINES: dict[str, Any] = {
    "Product Defect": {
        "description": "refunds and returns",
        "subflows": {
            "Return Due to Size": {
                "instructions": ["Ask why."],
                "actions": [{"button": "Pull up Account", "text": "Get the name.", "subtext": []}],
            },
            "Return Due to Color": {
                "instructions": ["Ask the colour."],
                "actions": [{"button": "Validate Purchase", "text": "Check it.", "subtext": []}],
            },
        },
    },
    "Storewide Query": {
        "description": "questions",
        "subflows": {"Timing": {"instructions": ["Look it up."], "actions": []}},
    },
    "Subscription Inquiry": {
        "description": "subscriptions",
        "subflows": {"Status Active": {"instructions": ["Check the account."], "actions": []}},
    },
}
"""Guidelines whose flows list the ontology's subflows in its order."""


def _section(text: str, title: str) -> str:
    return text.split(f"### {title}\n", 1)[1].split("\n#", 1)[0].strip()


def test_guidelines_map_to_intents_and_a_holdout_removes_their_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {**_files(), "guidelines.json": json.dumps(FULL_GUIDELINES).encode()}
    monkeypatch.setattr(
        abcd, "FILES", {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    )
    client, _ = _client(files)
    mapping = abcd.guideline_intents(FULL_GUIDELINES, ONTOLOGY)
    assert mapping == {
        ("Product Defect", "Return Due to Size"): "return_size",
        ("Product Defect", "Return Due to Color"): "return_color",
        ("Storewide Query", "Timing"): "timing",
        ("Subscription Inquiry", "Status Active"): "status_active",
    }
    held = abcd.held_out(tmp_path, 0.5, 3, client=client)
    assert len(held) == 2
    assert held == abcd.held_out_intents(list(mapping.values()), 0.5, 3)
    assert held == abcd.held_out_intents(list(reversed(mapping.values())), 0.5, 3)  # order-free
    text = abcd.guidelines(tmp_path, holdout=0.5, seed=3, client=client)
    full = abcd.guidelines(tmp_path, client=client)
    for (_, title), intent in mapping.items():
        assert f"### {title}" in text  # every request type is still named
        assert (_section(text, title) == "") == (intent in held)
        assert _section(full, title)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        abcd.held_out_intents(list(mapping.values()), 1.0, 0)
    with pytest.raises(abcd.DatasetError, match="does not match the ontology"):
        abcd.guideline_intents(GUIDELINES, ONTOLOGY)  # one subflow where the ontology has two


def test_the_registry_passes_a_holdout_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {**_files(), "guidelines.json": json.dumps(FULL_GUIDELINES).encode()}
    monkeypatch.setattr(
        abcd, "FILES", {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    )
    directory = tmp_path / "abcd"
    directory.mkdir()
    for name, data in files.items():
        (directory / name).write_bytes(data)
    settings = Settings(data_dir=tmp_path)
    held = registry.held_out_intents("abcd", settings, 0.5, 1)
    text = registry.policy("abcd", settings, holdout=0.5, seed=1)
    assert (
        sum(
            _section(text, title) == ""
            for _, title in abcd.guideline_intents(FULL_GUIDELINES, ONTOLOGY)
        )
        == len(held)
        == 2
    )
    assert all(_section(registry.policy("abcd", settings), t) for t in ("Timing", "Status Active"))
    with pytest.raises(ValueError, match="no written guidelines"):
        registry.held_out_intents("bitext", settings, 0.5, 1)


@pytest.mark.usefixtures("pinned")
def test_the_official_corpus_keeps_abcds_own_parts(tmp_path: Path) -> None:
    directory = tmp_path / "abcd"  # shared with the abcd corpus
    directory.mkdir()
    for name, data in _files().items():
        (directory / name).write_bytes(data)
    settings = Settings(data_dir=tmp_path, splits_dir=tmp_path / "splits")
    corpus = registry.load("abcd-official", settings)
    assert {
        name: [i.ticket.ticket_id for i in part] for name, part in corpus.splits.named().items()
    } == {
        "build": ["abcd-7"],
        "dev": ["abcd-8"],
        "test": ["abcd-10"],
    }
    assert not (tmp_path / "splits").exists()  # no frozen stratified split is written
    assert registry.tool_catalog("abcd-official", settings) == registry.tool_catalog(
        "abcd", settings
    )
    assert registry.policy("abcd-official", settings) == registry.policy("abcd", settings)


def test_corrupted_guidelines_name_wrong_buttons_in_the_drawn_procedures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {**_files(), "guidelines.json": json.dumps(FULL_GUIDELINES).encode()}
    monkeypatch.setattr(
        abcd, "FILES", {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    )
    client, _ = _client(files)
    mapping = abcd.guideline_intents(FULL_GUIDELINES, ONTOLOGY)
    chosen = abcd.held_out(tmp_path, 0.5, 3, client=client)  # the same draw as the holdout
    text = abcd.guidelines(tmp_path, corrupt=0.5, seed=3, client=client)
    full = abcd.guidelines(tmp_path, client=client)
    for (_, title), intent in mapping.items():
        changed = _section(text, title) != _section(full, title)
        assert changed == (intent in chosen)
        if intent in chosen:
            assert "for this request." in _section(text, title)  # the obsolete step
    corrupted = abcd.corrupt_guidelines(
        FULL_GUIDELINES, [("Product Defect", "Return Due to Size")], 0
    )
    steps = corrupted["Product Defect"]["subflows"]["Return Due to Size"]["actions"]
    assert len(steps) == 2  # one step added
    assert "Pull up Account" not in [s["button"] for s in steps]  # the documented one replaced
    assert all(s["button"] == "Validate Purchase" or "for this request" in s["text"] for s in steps)
    assert (
        FULL_GUIDELINES["Product Defect"]["subflows"]["Return Due to Size"]["actions"][0]["button"]
        == "Pull up Account"
    )  # the original is untouched
    with pytest.raises(ValueError, match="cannot be combined"):
        abcd.guidelines(tmp_path, holdout=0.5, corrupt=0.5, client=client)
