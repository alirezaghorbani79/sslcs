import hashlib
from pathlib import Path

import httpx
import pytest

from sslcs.adapters.datasets import bitext

CSV = (
    "flags,instruction,category,intent,response\n"
    'B,cancel order {{Order Number}},ORDER,cancel_order,"Sure, I can help"\n'
    "BL,   ,ORDER,cancel_order,empty instruction row\n"
    'BQ,"where is my refund, please",REFUND,track_refund,"line1\nline2"\n'
)


def _client(content: str, status: int = 200) -> tuple[httpx.Client, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, content=content.encode())

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


def test_parse_keeps_only_customer_text_and_labels() -> None:
    items = bitext.parse(CSV)
    assert [i.ticket.ticket_id for i in items] == ["bitext-00000", "bitext-00002"]
    assert items[0].ticket.text == "cancel order {{Order Number}}"
    assert (items[0].intent, items[0].category) == ("cancel_order", "ORDER")
    assert items[1].ticket.text == "where is my refund, please"
    assert items[0].response == "Sure, I can help"  # kept for dialogue-based baselines only
    assert items[1].response == "line1\nline2"
    for item in items:
        assert item.ticket.metadata == {}  # labels never ride along with the ticket
        assert "Sure" not in item.ticket.text


def test_parse_rejects_unexpected_columns() -> None:
    with pytest.raises(bitext.DatasetError, match="unexpected Bitext columns"):
        bitext.parse("a,b\n1,2\n")
    with pytest.raises(bitext.DatasetError):
        bitext.parse("")


def test_download_pins_revision_and_records_checksum(tmp_path: Path) -> None:
    client, requests = _client(CSV)
    path = bitext.download(tmp_path, client=client)
    assert path.read_text() == CSV
    assert bitext.REVISION in str(requests[0].url)
    checksum = (tmp_path / f"{bitext.FILENAME}.sha256").read_text().strip()
    assert checksum == hashlib.sha256(CSV.encode()).hexdigest()
    # second call: verified from disk, no download
    again, more_requests = _client("should not be fetched")
    assert bitext.download(tmp_path, client=again) == path
    assert more_requests == []
    assert len(bitext.load(tmp_path, client=again)) == 2


def test_corrupted_file_is_detected(tmp_path: Path) -> None:
    client, _ = _client(CSV)
    path = bitext.download(tmp_path, client=client)
    path.write_text(CSV + "tampered\n")
    with pytest.raises(bitext.DatasetError, match="checksum"):
        bitext.download(tmp_path, client=client)


def test_http_errors(tmp_path: Path) -> None:
    client, _ = _client("nope", status=404)
    with pytest.raises(bitext.DatasetError, match="HTTP 404"):
        bitext.download(tmp_path, client=client)

    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    offline = httpx.Client(transport=httpx.MockTransport(fail))
    with pytest.raises(bitext.DatasetError, match="offline"):
        bitext.download(tmp_path, client=offline)
    assert not (tmp_path / bitext.FILENAME).exists()
