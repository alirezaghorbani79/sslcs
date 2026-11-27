from pathlib import Path

from sslcs.adapters.choice_log import JsonlChoiceLog
from sslcs.ports.cache import Choice


def test_decisions_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "run" / "rerank-v2.jsonl"
    log = JsonlChoiceLog(path)
    assert len(log) == 0
    assert log.get("k1") is None
    log.put("k1", Choice(index=2))
    log.put("k2", Choice(index=None))
    assert log.get("k1") == Choice(index=2)
    reopened = JsonlChoiceLog(path)
    assert len(reopened) == 2
    assert reopened.get("k1") == Choice(index=2)
    assert reopened.get("k2") == Choice(index=None)


def test_a_cut_off_last_line_is_ignored_and_closed(tmp_path: Path) -> None:
    path = tmp_path / "rerank.jsonl"
    path.write_text('{"key": "k1", "index": 0}\n{"key": "k2", "ind')  # killed mid-write
    log = JsonlChoiceLog(path)
    assert len(log) == 1
    log.put("k3", Choice(index=1))
    reopened = JsonlChoiceLog(path)
    assert reopened.get("k3") == Choice(index=1)  # not glued to the broken line
    assert reopened.get("k2") is None
    assert len(reopened) == 2


def test_malformed_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "rerank.jsonl"
    path.write_text(
        'not json\n["list"]\n{"index": 1}\n{"key": "k", "index": "x"}\n{"key": "ok", "index": 3}\n'
    )
    log = JsonlChoiceLog(path)
    assert len(log) == 1
    assert log.get("ok") == Choice(index=3)
