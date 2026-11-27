"""Runtime configuration, from environment variables (prefix ``SSLCS_``) or a ``.env`` file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from sslcs.ports.llm import ReasoningEffort

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SSLCS_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    # teacher (offline, large model) - Claude Code headless, no API key
    teacher_script: Path = PROJECT_ROOT / "scripts" / "teacher.sh"
    teacher_model: str = "claude-sonnet-5"
    """Pinned model id (not an alias like ``sonnet``) so experiments stay reproducible."""
    teacher_effort: str | None = None
    teacher_timeout_s: float = 900.0
    teacher_max_calls: int | None = None
    teacher_max_cost_usd: float | None = None

    # executor (online, local small model) - any OpenAI-compatible server
    executor_base_url: str = "http://localhost:11434/v1"
    executor_api_key: str | None = None
    executor_model: str = "qwen3:8b"
    executor_reasoning_effort: ReasoningEffort | None = "none"
    executor_timeout_s: float = 300.0

    # routing
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # storage
    cache_dir: Path = PROJECT_ROOT / ".cache"
    runs_dir: Path = PROJECT_ROOT / "runs"
    data_dir: Path = PROJECT_ROOT / "data"
    """Downloaded corpora (git-ignored)."""
    splits_dir: Path = PROJECT_ROOT / "configs" / "splits"
    """Frozen split manifests (committed)."""
    merges_dir: Path = PROJECT_ROOT / "configs" / "merges"
    """Procedure-level intent merges and their annotation sheets (committed)."""
