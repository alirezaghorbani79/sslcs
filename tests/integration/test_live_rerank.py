"""The re-ranker with the real local model. Run with: pytest -m integration"""

import httpx
import pytest

from sslcs.config import Settings
from sslcs.wiring import build_reranker

pytestmark = pytest.mark.integration

SETTINGS = Settings()
SUMMARIES = [
    "Create account: open a new customer account (e.g. I want to sign up)",
    "Switch account tier: move an existing account to another plan (e.g. upgrade me to gold)",
    "Delete account: close the customer's account (e.g. remove my profile)",
]


def _ollama_up() -> bool:
    try:
        return httpx.get(SETTINGS.executor_base_url + "/models", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.mark.skipif(not _ollama_up(), reason="local model server not running")
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("i need to open a new account for my wife", 0),
        ("please move my current account from standard to platinum", 1),
        ("close my account for good, I don't use it", 2),
    ],
)
def test_reranker_picks_the_matching_procedure(text: str, expected: int) -> None:
    reranker = build_reranker(SETTINGS)
    assert reranker.choose(text, SUMMARIES) == expected
    assert reranker.calls == 1
