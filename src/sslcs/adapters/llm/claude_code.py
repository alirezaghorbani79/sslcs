"""``TeacherBackend`` that runs Claude Code headless through ``scripts/teacher.sh``.

Uses a Claude Code login (or the CLAUDE_CODE_OAUTH_TOKEN that the script reads from ``.env``)
instead of an API key. The shell script owns every Claude-specific flag, so the invocation can be
inspected and run by hand; this adapter only handles files, the subprocess, and the JSON result
envelope.
"""

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from sslcs.ports.llm import (
    JsonSchema,
    TeacherCallError,
    TeacherCompletion,
    TeacherRequest,
    Usage,
)

_LOGIN_HINT: Final = (
    " (run `claude` in your own terminal and log in with /login; the login is not visible from "
    "sandboxed processes, so teacher commands must be started from your terminal)"
)


class _EnvelopeUsage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0


class _Envelope(BaseModel):
    """The subset of Claude Code's ``--output-format json`` result that is read here."""

    model_config = ConfigDict(extra="ignore")
    is_error: bool = False
    result: str | None = None
    structured_output: JsonValue = None
    total_cost_usd: float | None = None
    duration_ms: int | None = None
    usage: _EnvelopeUsage = Field(default_factory=_EnvelopeUsage)
    model_usage: dict[str, JsonValue] = Field(
        default_factory=dict[str, JsonValue], alias="modelUsage"
    )


def _output(envelope: _Envelope) -> JsonValue:
    """The structured answer; falls back to parsing the text result (e.g. inside a code fence)."""
    if envelope.structured_output is not None:
        return envelope.structured_output
    text = (envelope.result or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        parsed: JsonValue = json.loads(text)
    except json.JSONDecodeError:
        return envelope.result  # let validation report it as an invalid answer
    return parsed


class ClaudeCodeTeacher:
    def __init__(
        self,
        script: Path,
        *,
        model: str,
        effort: str | None = None,
        timeout_s: float = 900.0,
    ) -> None:
        self._script = script
        self._model = model
        self._effort = effort
        self._timeout_s = timeout_s

    @property
    def model_name(self) -> str:
        return f"claude-code:{self._model}"

    def complete(self, request: TeacherRequest, schema: JsonSchema) -> TeacherCompletion:
        with tempfile.TemporaryDirectory(prefix="sslcs-teacher-") as tmp:
            schema_file = Path(tmp) / "schema.json"
            system_file = Path(tmp) / "system.txt"
            schema_file.write_text(json.dumps(schema), encoding="utf-8")
            system_file.write_text(request.system, encoding="utf-8")
            command = [
                str(self._script),
                "--model",
                self._model,
                "--schema-file",
                str(schema_file),
                "--system-file",
                str(system_file),
            ]
            if self._effort is not None:
                command += ["--effort", self._effort]
            process = self._run(command, request.prompt)
        envelope = self._envelope(process)
        if envelope.is_error:
            message = envelope.result or "unknown error"
            hint = _LOGIN_HINT if "not logged in" in message.lower() else ""
            raise TeacherCallError(f"Claude Code reported an error: {message}{hint}")
        models = list(envelope.model_usage)
        return TeacherCompletion(
            model=models[0] if models else self._model,
            output=_output(envelope),
            usage=Usage(
                input_tokens=envelope.usage.input_tokens
                + envelope.usage.cache_creation_input_tokens
                + envelope.usage.cache_read_input_tokens,
                output_tokens=envelope.usage.output_tokens,
                cost_usd=envelope.total_cost_usd,
                latency_s=(envelope.duration_ms or 0) / 1000,
            ),
        )

    def _run(self, command: list[str], prompt: str) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
            )
        except FileNotFoundError as exc:
            raise TeacherCallError(f"teacher script not found: {self._script}") from exc
        except PermissionError as exc:
            raise TeacherCallError(f"teacher script is not executable: {self._script}") from exc
        except subprocess.TimeoutExpired as exc:
            raise TeacherCallError(f"teacher timed out after {self._timeout_s:.0f}s") from exc

    @staticmethod
    def _envelope(process: subprocess.CompletedProcess[str]) -> _Envelope:
        try:
            return _Envelope.model_validate_json(process.stdout)
        except ValidationError as exc:
            detail = (process.stderr or process.stdout or "").strip()[-800:]
            hint = _LOGIN_HINT if "not logged in" in detail.lower() else ""
            raise TeacherCallError(
                f"teacher script failed (exit {process.returncode}): {detail}{hint}"
            ) from exc
