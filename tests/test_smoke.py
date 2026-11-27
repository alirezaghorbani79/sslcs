import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sslcs import smoke
from sslcs.adapters.embed.sentence_transformer import SentenceTransformerEmbedder
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.skill import Skill
from sslcs.ports.llm import ChatOptions, ChatResponse, ToolCall
from sslcs.smoke import CheckResult, SmokeReport
from tests.fakes import FakeChat, FakeEncoder, FakeTeacherBackend
from tests.helpers import IsolatedSettings, example_data

OPTIONS = ChatOptions(reasoning_effort="none")


def _tool_reply(arguments: dict[str, Any] | None) -> ChatResponse:
    call = ToolCall(
        call_id="c", name="get_order", raw_arguments=json.dumps(arguments), arguments=arguments
    )
    return ChatResponse(model="m", content="", tool_calls=(call,))


def test_run_check_captures_exceptions() -> None:
    def boom() -> tuple[bool, str, dict[str, Any]]:
        raise RuntimeError("down")

    result = smoke.run_check("executor", "x", boom)
    assert not result.ok
    assert result.detail == "RuntimeError: down"


def test_executor_tool_call_check() -> None:
    chat = FakeChat([_tool_reply({"order_id": "A-1234"}), _tool_reply({"order_id": "nope"})])
    ok, detail, data = smoke.executor_tool_call(chat, OPTIONS)()
    assert ok
    assert "get_order" in detail
    assert data["tool_calls"] == ['{"order_id": "A-1234"}']
    assert chat.calls[0].options == OPTIONS
    assert [t.name for t in chat.calls[0].tools] == ["get_order"]
    assert not smoke.executor_tool_call(chat, OPTIONS)()[0]


def test_executor_json_check() -> None:
    chat = FakeChat([ChatResponse(model="m", content='{"order_id": "A-1234"}')])
    ok, _, data = smoke.executor_json(chat, OPTIONS)()
    assert ok
    assert data == {"output": {"order_id": "A-1234"}}
    assert chat.calls[0].response_schema is not None


def test_embedder_check() -> None:
    class Keyword(FakeEncoder):
        def encode(self, sentences: list[str], **kwargs: Any) -> Any:
            return np.array(
                [[1.0, 0.0] if ("money" in s or "Refund" in s) else [0.0, 1.0] for s in sentences]
            )

    embedder = SentenceTransformerEmbedder("k", encoder=Keyword(dimension=2))
    ok, detail, data = smoke.embedder_ranking(embedder)()
    assert ok
    assert data["scores"] == [1.0, 0.0, 0.0]
    assert "dim=2" in detail


def test_teacher_checks() -> None:
    skill = example_data("request_refund")
    backend = FakeTeacherBackend([{"country": "France", "capital": "Paris"}, skill])
    teacher = Teacher(backend)
    ok, detail, _ = smoke.teacher_basic(teacher)()
    assert ok
    assert "cached=False" in detail
    ok, detail, data = smoke.teacher_skill(teacher)()
    assert ok
    assert "valid skill with 8 steps" in detail
    assert Skill.model_validate(data["skill"]).skill_id == "request_refund"


def test_teacher_skill_check_reports_invalid_output() -> None:
    teacher = Teacher(FakeTeacherBackend([{"skill_id": "x"}]))
    ok, detail, data = smoke.teacher_skill(teacher)()
    assert not ok
    assert "invalid skill" in detail
    assert data["errors"]


def _report(*oks: bool) -> SmokeReport:
    results = tuple(
        CheckResult(component="executor", name=f"c{i}", ok=ok, seconds=0.1, detail="d")
        for i, ok in enumerate(oks)
    )
    return SmokeReport(
        started_at=datetime(2026, 9, 26, 12, 0, tzinfo=UTC), settings={}, results=results
    )


def test_report_format_and_write(tmp_path: Path) -> None:
    report = _report(True, False)
    assert not report.ok
    text = smoke.format_report(report)
    assert "[PASS] executor c0" in text
    assert "[FAIL] executor c1" in text
    assert text.endswith("1/2 checks passed")
    path = smoke.write_report(report, tmp_path)
    assert path == tmp_path / "smoke" / "20260926-120000.json"
    assert SmokeReport.model_validate_json(path.read_text()) == report
    assert (tmp_path / "smoke" / "latest.json").read_text() == path.read_text()


def test_run_selects_components(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    replies = [
        _tool_reply({"order_id": "A-1234"}),
        ChatResponse(model="m", content='{"order_id": "A-1234"}'),
    ]

    def fake_executor(settings: Settings, model: str) -> FakeChat:
        return FakeChat(list(replies), model)

    monkeypatch.setattr(smoke, "build_executor", fake_executor)
    settings = IsolatedSettings(runs_dir=tmp_path)
    report = smoke.run(settings, ["executor"], ["m1"])
    assert [r.name for r in report.results] == ["m1: tool call", "m1: json output"]
    assert report.ok
    assert report.teacher_usage == {}


def test_run_teacher_records_usage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    backend = FakeTeacherBackend(
        [{"country": "France", "capital": "Paris"}, example_data("request_refund")]
    )

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    monkeypatch.setattr(smoke, "build_teacher", fake_teacher)
    report = smoke.run(IsolatedSettings(), ["teacher"], [])
    assert report.ok
    assert set(report.teacher_usage) == {"smoke_basic", "smoke_skill"}


def test_run_embedder_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(settings: Settings) -> Any:
        raise OSError("no network")

    monkeypatch.setattr(smoke, "build_embedder", fail)
    report = smoke.run(IsolatedSettings(), ["embedder"], [])
    assert not report.ok
    assert report.results[0].detail == "OSError: no network"


def test_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(settings: Settings, components: list[str], models: list[str]) -> SmokeReport:
        seen.update(components=components, models=models)
        return _report(True)

    monkeypatch.setattr(smoke, "run", fake_run)
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path))
    assert smoke.main(["--only", "executor", "--executor-model", "a", "--executor-model", "b"]) == 0
    assert seen == {"components": ["executor"], "models": ["a", "b"]}
    out = capsys.readouterr().out
    assert "1/1 checks passed" in out
    assert "report:" in out

    def failing_run(settings: Settings, components: list[str], models: list[str]) -> SmokeReport:
        return _report(False)

    monkeypatch.setattr(smoke, "run", failing_run)
    assert smoke.main([]) == 1
