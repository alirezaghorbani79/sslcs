from pathlib import Path

import pytest
from pydantic_settings import SettingsConfigDict

from sslcs.adapters.embed.sentence_transformer import SentenceTransformerEmbedder
from sslcs.adapters.llm.openai_compat import OpenAICompatChat
from sslcs.application.induction.pipeline import InductionConfig
from sslcs.application.rerank import LLMReranker
from sslcs.application.routing import RouterConfig
from sslcs.application.teacher import Teacher
from sslcs.config import PROJECT_ROOT, Settings
from sslcs.routing_setups import SETUPS, V1, V2, V2_EMBED
from sslcs.wiring import (
    build_embedder,
    build_executor,
    build_reranker,
    build_route_embedder,
    build_teacher,
    executor_options,
)
from tests.fakes import FakeEncoder
from tests.helpers import IsolatedSettings


def test_defaults() -> None:
    settings = IsolatedSettings()
    assert settings.teacher_model == "claude-sonnet-5"
    assert settings.teacher_script == PROJECT_ROOT / "scripts" / "teacher.sh"
    assert settings.executor_model == "qwen3:8b"
    assert settings.executor_reasoning_effort == "none"
    assert settings.executor_base_url == "http://localhost:11434/v1"
    assert settings.embed_model == "BAAI/bge-small-en-v1.5"
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_environment_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSLCS_TEACHER_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("SSLCS_TEACHER_MAX_CALLS", "7")
    monkeypatch.setenv("SSLCS_EXECUTOR_REASONING_EFFORT", "high")
    settings = IsolatedSettings()
    assert settings.teacher_model == "claude-opus-5-5"
    assert settings.teacher_max_calls == 7
    assert settings.executor_reasoning_effort == "high"


def test_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SSLCS_EXECUTOR_MODEL=llama3\nUNRELATED=1\n")

    class FromFile(Settings):
        model_config = SettingsConfigDict(env_prefix="SSLCS_", env_file=env_file, extra="ignore")

    assert FromFile().executor_model == "llama3"


def test_invalid_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SSLCS_EXECUTOR_REASONING_EFFORT", "extreme")
    with pytest.raises(ValueError, match="reasoning_effort"):
        IsolatedSettings()


def test_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = IsolatedSettings(cache_dir=tmp_path, teacher_model="m")
    teacher = build_teacher(settings)
    assert isinstance(teacher, Teacher)
    assert teacher.model_name == "claude-code:m"
    executor = build_executor(settings)
    assert isinstance(executor, OpenAICompatChat)
    assert executor.model_name == "qwen3:8b"
    assert build_executor(settings, "other").model_name == "other"
    assert executor_options(settings).reasoning_effort == "none"
    local = build_teacher(IsolatedSettings(cache_dir=tmp_path, teacher_model="local:qwen3:8b"))
    assert local.model_name == "qwen3:8b"  # served by the executor's server, not Claude Code

    def fake_load(model_name: str, device: str | None) -> FakeEncoder:
        return FakeEncoder()

    monkeypatch.setattr("sslcs.adapters.embed.sentence_transformer._load", fake_load)
    embedder = build_embedder(settings)
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"


def test_routing_builders(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_load(model_name: str, device: str | None) -> FakeEncoder:
        return FakeEncoder()

    monkeypatch.setattr("sslcs.adapters.embed.sentence_transformer._load", fake_load)
    assert build_route_embedder(V2).model_name == "sentence-transformers/all-mpnet-base-v2"
    reranker = build_reranker(IsolatedSettings())
    assert isinstance(reranker, LLMReranker)
    assert reranker.calls == 0


def test_routing_setups() -> None:
    assert set(SETUPS) == {"v1", "v2-embed", "v2"}
    # v1 is exactly the router induction runs were evaluated with
    assert V1.embed_model == IsolatedSettings().embed_model
    assert V1.router == RouterConfig()
    assert V1.rerank is None
    assert V1.route_threshold == InductionConfig().route_threshold
    # v2 = v2-embed + re-ranking, nothing else
    assert V2.model_copy(update={"name": "v2-embed", "rerank": None}) == V2_EMBED
    assert V2.rerank is not None
