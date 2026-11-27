"""BANKING77 (Casanueva et al., 2020): 13,083 real online-banking customer queries, 77 intents.

https://github.com/PolyAI-LDN/task-specific-datasets (license CC-BY-4.0). The original train and
test CSVs are downloaded from a pinned commit and must match the SHA-256 recorded here.

The two official files are pooled and split by the frozen stratified protocol, as for Bitext.
Only the query becomes ticket text; ``category`` (the intent label) is used for evaluation only.
"""

import csv
import hashlib
import io
from pathlib import Path
from typing import Final

import httpx

from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.data import LabeledTicket

DATASET: Final = "banking77"
COMMIT: Final = "9d081458ff52e53cf7e848f414e6e9344e4e6696"
BASE_URL: Final = (
    f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data"
)
FILES: Final = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
"""Official file -> expected SHA-256."""


class DatasetError(RuntimeError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(directory: Path, *, client: httpx.Client | None = None) -> dict[str, Path]:
    """Fetch both files once; every call verifies them against the pinned checksums."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    http: httpx.Client | None = client
    for part, expected in FILES.items():
        target = directory / f"{part}.csv"
        if not target.exists():
            http = http or httpx.Client(timeout=120, follow_redirects=True)
            try:
                response = http.get(f"{BASE_URL}/{part}.csv")
            except httpx.HTTPError as exc:
                raise DatasetError(f"could not download BANKING77 {part}: {exc}") from exc
            if response.status_code != 200:
                raise DatasetError(
                    f"could not download BANKING77 {part}: HTTP {response.status_code}"
                )
            if _sha256(response.content) != expected:
                raise DatasetError(f"downloaded BANKING77 {part} does not match the pinned hash")
            partial = target.with_suffix(".part")
            partial.write_bytes(response.content)
            partial.replace(target)
        if _sha256(target.read_bytes()) != expected:
            raise DatasetError(f"{target} does not match the pinned BANKING77 checksum")
        paths[part] = target
    return paths


def parse(text: str, part: str) -> list[LabeledTicket]:
    """Parse one official file. Ticket ids are stable row numbers (``b77-train-00000`` ...)."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or not {"text", "category"} <= set(reader.fieldnames):
        raise DatasetError(f"unexpected BANKING77 columns: {reader.fieldnames}")
    items: list[LabeledTicket] = []
    for row_number, row in enumerate(reader):
        query = (row["text"] or "").strip()
        if not query:
            continue
        ticket = Ticket(
            ticket_id=TicketId(f"b77-{part}-{row_number:05d}"), text=query, channel=DATASET
        )
        items.append(LabeledTicket(ticket=ticket, intent=row["category"]))
    return items


def load(directory: Path, *, client: httpx.Client | None = None) -> list[LabeledTicket]:
    paths = download(directory, client=client)
    items: list[LabeledTicket] = []
    for part in FILES:
        items += parse(paths[part].read_text(encoding="utf-8"), part)
    return items
