"""Tests for scripts/teacher.sh itself, with a fake ``claude`` executable on PATH."""

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "teacher.sh"

FAKE_CLAUDE = """#!/usr/bin/env python3
import json, os, sys
print(json.dumps({"args": sys.argv[1:], "stdin": sys.stdin.read(), "cwd": os.getcwd(),
                  "env": sorted(k for k in os.environ if k.startswith("CLAUDE")),
                  "token": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")}))
"""


@pytest.fixture
def fake_path(tmp_path: Path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    return f"{bin_dir}:{os.environ['PATH']}"


def _run(
    args: list[str], path: str, stdin: str = "", **env: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SCRIPT), *args],
        input=stdin,
        capture_output=True,
        text=True,
        env={
            "PATH": path,
            "HOME": os.environ.get("HOME", "/tmp"),
            # never read the developer's real .env (it holds a real token)
            "SSLCS_ENV_FILE": "/nonexistent/.env",
            **env,
        },
        check=False,
    )


def test_builds_headless_command(tmp_path: Path, fake_path: str) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text('{"type": "object"}')
    system = tmp_path / "system.txt"
    system.write_text("Be precise.")
    result = _run(
        [
            "--schema-file",
            str(schema),
            "--system-file",
            str(system),
            "--model",
            "m1",
            "--effort",
            "high",
        ],
        fake_path,
        stdin="the prompt",
    )
    assert result.returncode == 0, result.stderr
    seen = json.loads(result.stdout)
    args: list[str] = seen["args"]
    for flag in ("-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in args
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--output-format") + 1] == "json"
    assert args[args.index("--model") + 1] == "m1"
    assert args[args.index("--json-schema") + 1] == '{"type": "object"}'
    assert args[args.index("--system-prompt") + 1] == "Be precise."
    assert args[args.index("--effort") + 1] == "high"
    assert seen["stdin"] == "the prompt"
    assert Path(seen["cwd"]).resolve() != Path.cwd().resolve()
    assert not Path(seen["cwd"]).exists()  # temporary working directory was removed


def test_defaults_and_env_model(tmp_path: Path, fake_path: str) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text("{}")
    seen = json.loads(_run(["--schema-file", str(schema)], fake_path).stdout)
    assert seen["args"][seen["args"].index("--model") + 1] == "claude-sonnet-5"
    assert "--system-prompt" not in seen["args"]
    assert "--effort" not in seen["args"]
    seen = json.loads(
        _run(["--schema-file", str(schema)], fake_path, SSLCS_TEACHER_MODEL="m2").stdout
    )
    assert seen["args"][seen["args"].index("--model") + 1] == "m2"


def test_strips_enclosing_claude_code_session_env(tmp_path: Path, fake_path: str) -> None:
    schema = tmp_path / "schema.json"
    schema.write_text("{}")
    result = _run(
        ["--schema-file", str(schema)],
        fake_path,
        CLAUDECODE="1",
        CLAUDE_CODE_SESSION_ID="abc",
        CLAUDE_CONFIG_DIR="/keep/me",
    )
    assert json.loads(result.stdout)["env"] == ["CLAUDE_CONFIG_DIR"]


def test_schema_file_required(fake_path: str) -> None:
    result = _run([], fake_path)
    assert result.returncode == 2
    assert "--schema-file is required" in result.stderr


def test_unknown_argument(fake_path: str) -> None:
    result = _run(["--bogus"], fake_path)
    assert result.returncode == 2
    assert "unknown argument: --bogus" in result.stderr


def test_help(fake_path: str) -> None:
    result = _run(["--help"], fake_path)
    assert result.returncode == 0
    assert "Usage:" in result.stdout


def _schema(tmp_path: Path) -> str:
    schema = tmp_path / "schema.json"
    schema.write_text("{}")
    return str(schema)


def test_no_token_by_default(tmp_path: Path, fake_path: str) -> None:
    seen = json.loads(_run(["--schema-file", _schema(tmp_path)], fake_path).stdout)
    assert seen["token"] is None


def test_token_from_environment_is_kept(tmp_path: Path, fake_path: str) -> None:
    result = _run(
        ["--schema-file", _schema(tmp_path)],
        fake_path,
        CLAUDE_CODE_OAUTH_TOKEN="from-env",
        CLAUDE_CODE_SESSION_ID="dropped",
    )
    seen = json.loads(result.stdout)
    assert seen["token"] == "from-env"
    assert seen["env"] == ["CLAUDE_CODE_OAUTH_TOKEN"]


@pytest.mark.parametrize(
    "line",
    [
        "CLAUDE_CODE_OAUTH_TOKEN=tok-123",
        'CLAUDE_CODE_OAUTH_TOKEN="tok-123"',
        "export CLAUDE_CODE_OAUTH_TOKEN='tok-123'  ",
    ],
)
def test_token_from_env_file(tmp_path: Path, fake_path: str, line: str) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"# comment\nOTHER=1\nCLAUDE_CODE_OAUTH_TOKEN=old\n{line}\n")
    result = _run(["--schema-file", _schema(tmp_path)], fake_path, SSLCS_ENV_FILE=str(env_file))
    assert json.loads(result.stdout)["token"] == "tok-123"


def test_environment_token_wins_over_env_file(tmp_path: Path, fake_path: str) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("CLAUDE_CODE_OAUTH_TOKEN=from-file\n")
    result = _run(
        ["--schema-file", _schema(tmp_path)],
        fake_path,
        SSLCS_ENV_FILE=str(env_file),
        CLAUDE_CODE_OAUTH_TOKEN="from-env",
    )
    assert json.loads(result.stdout)["token"] == "from-env"


def test_env_file_without_token(tmp_path: Path, fake_path: str) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SSLCS_TEACHER_MODEL=x\n")
    result = _run(["--schema-file", _schema(tmp_path)], fake_path, SSLCS_ENV_FILE=str(env_file))
    assert json.loads(result.stdout)["token"] is None
