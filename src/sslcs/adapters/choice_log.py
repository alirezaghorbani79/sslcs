"""``ChoiceStore`` as an append-only JSON-lines file.

Each decision is written and flushed as soon as it is made, so stopping a run at any moment
loses at most the decision being made. A line cut off by an interruption is ignored on reload.
"""

import json
from pathlib import Path

from pydantic import ValidationError

from sslcs.ports.cache import Choice


class JsonlChoiceLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._choices: dict[str, Choice] = {}
        if path.exists():
            text = path.read_text(encoding="utf-8")
            if text and not text.endswith("\n"):
                with path.open("a", encoding="utf-8") as log:
                    log.write("\n")  # close a cut-off line so the next record starts cleanly
            for line in text.splitlines():
                try:
                    record = json.loads(line)
                    self._choices[str(record["key"])] = Choice(index=record["index"])
                except (json.JSONDecodeError, KeyError, TypeError, ValidationError):
                    continue  # a partial last line from an interrupted write

    def __len__(self) -> int:
        return len(self._choices)

    def get(self, key: str) -> Choice | None:
        return self._choices.get(key)

    def put(self, key: str, choice: Choice) -> None:
        self._choices[key] = choice
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"key": key, "index": choice.index}) + "\n")
            log.flush()
