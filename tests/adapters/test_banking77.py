import hashlib
from pathlib import Path

import httpx
import pytest

from sslcs.adapters.datasets import banking77, registry
from sslcs.config import Settings
from tests.helpers import IsolatedSettings

TRAIN = "text,category\nI am still waiting on my card?,card_arrival\n  ,card_arrival\n"
TEST = 'text,category\n"How do I top up, please?",top_up_failed\n'


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _client(files: dict[str, str]) -> tuple[httpx.Client, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        name = request.url.path.rsplit("/", 1)[-1].removesuffix(".csv")
        if name not in files:
            return httpx.Response(404)
        return httpx.Response(200, content=files[name].encode())

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the test files' hashes instead of the real ones."""
    monkeypatch.setattr(banking77, "FILES", {"train": _hash(TRAIN), "test": _hash(TEST)})


def test_parse_keeps_only_the_query_and_its_label() -> None:
    items = banking77.parse(TRAIN, "train")
    assert [i.ticket.ticket_id for i in items] == ["b77-train-00000"]  # empty row skipped
    assert items[0].ticket.text == "I am still waiting on my card?"
    assert items[0].intent == "card_arrival"
    assert items[0].ticket.channel == "banking77"
    assert (items[0].category, items[0].response) == ("", "")
    assert items[0].ticket.metadata == {}
    with pytest.raises(banking77.DatasetError, match="unexpected BANKING77 columns"):
        banking77.parse("a,b\n1,2\n", "train")


@pytest.mark.usefixtures("pinned")
def test_download_uses_the_pinned_commit_and_verifies_hashes(tmp_path: Path) -> None:
    client, requests = _client({"train": TRAIN, "test": TEST})
    items = banking77.load(tmp_path, client=client)
    assert [i.ticket.ticket_id for i in items] == ["b77-train-00000", "b77-test-00000"]
    assert all(banking77.COMMIT in str(r.url) for r in requests)
    assert len(requests) == 2
    again, more = _client({})
    assert len(banking77.load(tmp_path, client=again)) == 2  # from disk, verified
    assert more == []


@pytest.mark.usefixtures("pinned")
def test_tampered_or_failed_downloads_are_rejected(tmp_path: Path) -> None:
    client, _ = _client({"train": TRAIN + "x,y\n", "test": TEST})
    with pytest.raises(banking77.DatasetError, match="does not match the pinned hash"):
        banking77.download(tmp_path / "a", client=client)
    missing, _ = _client({"train": TRAIN})
    with pytest.raises(banking77.DatasetError, match="HTTP 404"):
        banking77.download(tmp_path / "b", client=missing)
    good, _ = _client({"train": TRAIN, "test": TEST})
    banking77.download(tmp_path / "c", client=good)
    (tmp_path / "c" / "test.csv").write_text("changed")
    with pytest.raises(banking77.DatasetError, match="pinned BANKING77 checksum"):
        banking77.download(tmp_path / "c", client=good)

    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    with pytest.raises(banking77.DatasetError, match="could not download"):
        banking77.download(
            tmp_path / "d", client=httpx.Client(transport=httpx.MockTransport(broken))
        )


def test_registry_loads_a_corpus_with_frozen_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = "".join(
        f"query {i} about cards,card_arrival\nquery {i} on top up,top_up\n" for i in range(10)
    )
    train, test = "text,category\n" + rows, "text,category\nlast one,top_up\n"
    monkeypatch.setattr(banking77, "FILES", {"train": _hash(train), "test": _hash(test)})
    settings: Settings = IsolatedSettings(
        data_dir=tmp_path / "data", splits_dir=tmp_path / "splits", runs_dir=tmp_path / "runs"
    )
    directory = settings.data_dir / "banking77"
    directory.mkdir(parents=True)
    (directory / "train.csv").write_text(train)
    (directory / "test.csv").write_text(test)
    cache = registry.CorpusCache(settings)
    corpus = cache.get("banking77")
    assert cache.get("banking77") is corpus  # loaded once
    assert corpus.intents == ["card_arrival", "top_up"]
    assert len(corpus.items) == 21
    assert sum(len(s) for s in corpus.splits.named().values()) == 21
    assert (settings.splits_dir / "banking77.json").exists()
    assert registry.NAMES == ("abcd", "abcd-official", "banking77", "bitext")
    with pytest.raises(ValueError, match="unknown dataset"):
        registry.load("nope", settings)
