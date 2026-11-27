"""``CompletionCache`` storing one JSON file per completion.

Files are plain JSON so a cached teacher answer can be read, diffed and archived with the
experiment that produced it.
"""

import uuid
from pathlib import Path

from pydantic import ValidationError

from sslcs.ports.llm import TeacherCompletion


class FileCompletionCache:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def _path(self, key: str) -> Path:
        if not key.isalnum():
            raise ValueError(f"invalid cache key {key!r}")
        return self._directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> TeacherCompletion | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return TeacherCompletion.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            return None  # corrupt entry (e.g. interrupted write): treat as a miss

    def put(self, key: str, completion: TeacherCompletion) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")  # unique: safe under concurrency
        tmp.write_text(completion.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic: readers never see a half-written file
