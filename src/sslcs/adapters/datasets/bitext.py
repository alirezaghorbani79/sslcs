"""Bitext customer-support corpus (26,872 single-message tickets, 27 intents, 11 categories).

https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
License CDLA-Sharing-1.0. Downloaded from a pinned revision and verified by SHA-256.

Only the customer's message (``instruction``) becomes ticket text. ``intent`` and ``category``
become evaluation labels; the synthetic agent ``response`` is kept for dialogue-based baselines
(Orchestration-Free) only.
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

REVISION: Final = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
FILENAME: Final = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
URL: Final = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    f"/resolve/{REVISION}/{FILENAME}"
)
DATASET: Final = "bitext"


class DatasetError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(directory: Path, *, client: httpx.Client | None = None) -> Path:
    """Fetch the CSV once; later calls verify the recorded checksum instead of downloading."""
    target = directory / FILENAME
    checksum_file = directory / f"{FILENAME}.sha256"
    if target.exists() and checksum_file.exists():
        if _sha256(target) != checksum_file.read_text().strip():
            raise DatasetError(f"{target} does not match its recorded checksum")
        return target
    directory.mkdir(parents=True, exist_ok=True)
    http = client or httpx.Client(timeout=120, follow_redirects=True)
    try:
        response = http.get(URL)
    except httpx.HTTPError as exc:
        raise DatasetError(f"could not download Bitext: {exc}") from exc
    if response.status_code != 200:
        raise DatasetError(f"could not download Bitext: HTTP {response.status_code}")
    partial = target.with_suffix(".part")
    partial.write_bytes(response.content)
    partial.replace(target)
    checksum_file.write_text(_sha256(target) + "\n")
    return target


def parse(text: str) -> list[LabeledTicket]:
    """Parse the CSV. Ticket ids are stable row numbers (``bitext-00000`` ...)."""
    reader = csv.DictReader(io.StringIO(text))
    required = {"instruction", "intent", "category"}
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise DatasetError(f"unexpected Bitext columns: {reader.fieldnames}")
    items: list[LabeledTicket] = []
    for row_number, row in enumerate(reader):
        text_ = (row["instruction"] or "").strip()
        if not text_:
            continue
        ticket = Ticket(
            ticket_id=TicketId(f"bitext-{row_number:05d}"), text=text_, channel="bitext"
        )
        items.append(
            LabeledTicket(
                ticket=ticket,
                intent=row["intent"],
                category=row["category"],
                response=(row.get("response") or "").strip(),
            )
        )
    return items


def load(directory: Path, *, client: httpx.Client | None = None) -> list[LabeledTicket]:
    path = download(directory, client=client)
    return parse(path.read_text(encoding="utf-8"))
