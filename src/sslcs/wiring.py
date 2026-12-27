"""Composition root: builds concrete adapters from ``Settings``.

The only module that knows every adapter; everything else depends on ports.
"""

from sslcs.adapters.embed.sentence_transformer import SentenceTransformerEmbedder
from sslcs.adapters.file_cache import FileCompletionCache
from sslcs.adapters.llm.chat_teacher import ChatTeacher
from sslcs.adapters.llm.claude_code import ClaudeCodeTeacher
from sslcs.adapters.llm.openai_compat import OpenAICompatChat
from sslcs.application.budget import BudgetMeter
from sslcs.application.rerank import LLMReranker
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.ports.llm import ChatOptions, TeacherBackend

LOCAL_TEACHER_PREFIX = "local:"
"""A teacher model named ``local:<model>`` is served by the executor's OpenAI-compatible server."""


def build_teacher(settings: Settings) -> Teacher:
    backend: TeacherBackend
    if settings.teacher_model.startswith(LOCAL_TEACHER_PREFIX):
        local = settings.teacher_model.removeprefix(LOCAL_TEACHER_PREFIX)
        backend = ChatTeacher(build_executor(settings, model=local), executor_options(settings))
    else:
        backend = ClaudeCodeTeacher(
            settings.teacher_script,
            model=settings.teacher_model,
            effort=settings.teacher_effort,
            timeout_s=settings.teacher_timeout_s,
        )
    return Teacher(
        backend,
        cache=FileCompletionCache(settings.cache_dir / "teacher"),
        meter=BudgetMeter(settings.teacher_max_calls, settings.teacher_max_cost_usd),
    )


def build_executor(settings: Settings, model: str | None = None) -> OpenAICompatChat:
    return OpenAICompatChat(
        model or settings.executor_model,
        settings.executor_base_url,
        api_key=settings.executor_api_key,
        timeout_s=settings.executor_timeout_s,
    )


def executor_options(settings: Settings) -> ChatOptions:
    return ChatOptions(reasoning_effort=settings.executor_reasoning_effort)


def build_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings.embed_model)


def build_route_embedder(setup: RoutingSetup) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(setup.embed_model)


def build_reranker(settings: Settings) -> LLMReranker:
    """Re-ranking uses the local executor model (thinking off, deterministic)."""
    return LLMReranker(build_executor(settings), executor_options(settings))
