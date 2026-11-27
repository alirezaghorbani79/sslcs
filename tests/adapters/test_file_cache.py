from pathlib import Path

import pytest

from sslcs.adapters.file_cache import FileCompletionCache
from sslcs.ports.llm import TeacherCompletion, Usage

KEY = "ab" + "0" * 62
COMPLETION = TeacherCompletion(model="m", output={"x": [1, 2]}, usage=Usage(cost_usd=0.1))


def test_roundtrip(tmp_path: Path) -> None:
    cache = FileCompletionCache(tmp_path)
    assert cache.get(KEY) is None
    cache.put(KEY, COMPLETION)
    assert cache.get(KEY) == COMPLETION
    assert (tmp_path / "ab" / f"{KEY}.json").exists()
    assert not list(tmp_path.rglob("*.tmp"))


def test_overwrite(tmp_path: Path) -> None:
    cache = FileCompletionCache(tmp_path)
    cache.put(KEY, COMPLETION)
    newer = COMPLETION.model_copy(update={"output": "new"})
    cache.put(KEY, newer)
    assert cache.get(KEY) == newer


def test_corrupt_entry_is_a_miss(tmp_path: Path) -> None:
    cache = FileCompletionCache(tmp_path)
    cache.put(KEY, COMPLETION)
    (tmp_path / "ab" / f"{KEY}.json").write_text("{truncated")
    assert cache.get(KEY) is None


@pytest.mark.parametrize("key", ["../escape", "a/b", ""])
def test_rejects_unsafe_keys(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError, match="invalid cache key"):
        FileCompletionCache(tmp_path).get(key)
