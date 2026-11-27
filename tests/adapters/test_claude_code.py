import json
import stat
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

from sslcs.adapters.llm.claude_code import ClaudeCodeTeacher
from sslcs.ports.llm import TeacherCallError, TeacherRequest

REQUEST = TeacherRequest(task="t", system="You are precise.", prompt="Capital of France?")
SCHEMA: dict[str, JsonValue] = {"type": "object", "properties": {"capital": {"type": "string"}}}


def _envelope(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "type": "result",
        "is_error": False,
        "result": "",
        "structured_output": {"capital": "Paris"},
        "total_cost_usd": 0.0123,
        "duration_ms": 2500,
        "usage": {
            "input_tokens": 10,
            "cache_creation_input_tokens": 100,
            "cache_read_input_tokens": 1000,
            "output_tokens": 20,
        },
        "modelUsage": {"claude-sonnet-5": {"inputTokens": 1110}},
    }
    return {**base, **fields}


def _fake_script(tmp_path: Path, stdout: str, exit_code: int = 0, stderr: str = "") -> Path:
    """A stand-in for teacher.sh that records its arguments, stdin and input files."""
    (tmp_path / "stdout.txt").write_text(stdout)
    (tmp_path / "stderr.txt").write_text(stderr)
    script = tmp_path / "teacher.sh"
    script.write_text(
        f"""#!/usr/bin/env bash
printf '%s\\n' "$@" > "{tmp_path}/args.txt"
cat > "{tmp_path}/stdin.txt"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --schema-file) cp "$2" "{tmp_path}/schema.json"; shift 2 ;;
    --system-file) cp "$2" "{tmp_path}/system.txt"; shift 2 ;;
    *) shift ;;
  esac
done
cat "{tmp_path}/stdout.txt"
cat "{tmp_path}/stderr.txt" >&2
exit {exit_code}
"""
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_successful_call(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, json.dumps(_envelope()))
    teacher = ClaudeCodeTeacher(script, model="claude-sonnet-5", effort="high")
    completion = teacher.complete(REQUEST, SCHEMA)
    assert completion.output == {"capital": "Paris"}
    assert completion.model == "claude-sonnet-5"
    assert completion.usage.input_tokens == 1110
    assert completion.usage.output_tokens == 20
    assert completion.usage.cost_usd == 0.0123
    assert completion.usage.latency_s == 2.5
    args = (tmp_path / "args.txt").read_text().split("\n")
    assert args[:2] == ["--model", "claude-sonnet-5"]
    assert "--effort" in args
    assert args[args.index("--effort") + 1] == "high"
    assert (tmp_path / "stdin.txt").read_text() == REQUEST.prompt
    assert json.loads((tmp_path / "schema.json").read_text()) == SCHEMA
    assert (tmp_path / "system.txt").read_text() == REQUEST.system


def test_model_name_includes_backend() -> None:
    assert ClaudeCodeTeacher(Path("x"), model="m").model_name == "claude-code:m"


def test_no_effort_flag_by_default(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, json.dumps(_envelope()))
    ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA)
    assert "--effort" not in (tmp_path / "args.txt").read_text()


def test_model_falls_back_to_configured(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, json.dumps(_envelope(modelUsage={})))
    assert ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA).model == "m"


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ('{"capital": "Paris"}', {"capital": "Paris"}),
        ('```json\n{"capital": "Paris"}\n```', {"capital": "Paris"}),
        ("Paris, obviously", "Paris, obviously"),
    ],
)
def test_falls_back_to_text_result(tmp_path: Path, result: str, expected: object) -> None:
    script = _fake_script(tmp_path, json.dumps(_envelope(structured_output=None, result=result)))
    assert ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA).output == expected


def test_reported_error_with_login_hint(tmp_path: Path) -> None:
    envelope = _envelope(is_error=True, result="Not logged in · Please run /login")
    script = _fake_script(tmp_path, json.dumps(envelope), exit_code=1)
    with pytest.raises(TeacherCallError, match=r"Not logged in.*your own terminal"):
        ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA)


def test_reported_error_without_hint(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, json.dumps(_envelope(is_error=True, result="overloaded")))
    with pytest.raises(TeacherCallError, match="overloaded") as info:
        ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA)
    assert "your own terminal" not in str(info.value)


def test_non_json_output(tmp_path: Path) -> None:
    script = _fake_script(tmp_path, "", exit_code=2, stderr="teacher.sh: --schema-file is required")
    with pytest.raises(TeacherCallError, match=r"exit 2.*schema-file is required"):
        ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA)


def test_missing_script(tmp_path: Path) -> None:
    with pytest.raises(TeacherCallError, match="not found"):
        ClaudeCodeTeacher(tmp_path / "nope.sh", model="m").complete(REQUEST, SCHEMA)


def test_script_not_executable(tmp_path: Path) -> None:
    script = tmp_path / "teacher.sh"
    script.write_text("#!/bin/sh\n")
    with pytest.raises(TeacherCallError, match="not executable"):
        ClaudeCodeTeacher(script, model="m").complete(REQUEST, SCHEMA)


def test_timeout(tmp_path: Path) -> None:
    script = tmp_path / "slow.sh"
    script.write_text("#!/usr/bin/env bash\nsleep 5\n")
    script.chmod(0o755)
    with pytest.raises(TeacherCallError, match="timed out"):
        ClaudeCodeTeacher(script, model="m", timeout_s=0.2).complete(REQUEST, SCHEMA)
