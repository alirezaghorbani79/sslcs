"""Live checks against local services. Run with: pytest -m integration"""

import httpx
import pytest

from sslcs import smoke
from sslcs.config import Settings
from sslcs.wiring import build_embedder, build_executor, executor_options

pytestmark = pytest.mark.integration

SETTINGS = Settings()


def _ollama_up() -> bool:
    try:
        return httpx.get(SETTINGS.executor_base_url + "/models", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


needs_ollama = pytest.mark.skipif(not _ollama_up(), reason="model server not reachable")


@needs_ollama
@pytest.mark.parametrize("model", [SETTINGS.executor_model, smoke.XLAM])
def test_executor_tool_call(model: str) -> None:
    check = smoke.executor_tool_call(build_executor(SETTINGS, model), executor_options(SETTINGS))
    ok, detail, _ = check()
    assert ok, detail


@needs_ollama
@pytest.mark.parametrize("model", [SETTINGS.executor_model, smoke.XLAM])
def test_executor_json(model: str) -> None:
    ok, detail, _ = smoke.executor_json(
        build_executor(SETTINGS, model), executor_options(SETTINGS)
    )()
    assert ok, detail


def test_embedder() -> None:
    ok, detail, _ = smoke.embedder_ranking(build_embedder(SETTINGS))()
    assert ok, detail
