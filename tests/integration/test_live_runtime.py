"""The refund skill executed by the real local model. Run with: pytest -m integration"""

import httpx
import pytest
from pydantic import JsonValue

from sslcs.adapters.runtime import InMemoryTools, ScriptedCustomer, ToolError
from sslcs.adapters.skill_yaml import read_skill
from sslcs.application.runtime.actor import StepActor
from sslcs.application.runtime.executor import GraphExecutor
from sslcs.config import Settings
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.domain.trace import Outcome
from sslcs.wiring import build_executor, executor_options
from tests.application.test_runtime import CATALOG
from tests.helpers import EXAMPLES

pytestmark = pytest.mark.integration

SETTINGS = Settings()
SKILL = read_skill(EXAMPLES / "request_refund.yaml")


def _ollama_up() -> bool:
    try:
        return httpx.get(SETTINGS.executor_base_url + "/models", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def _tools(total: int) -> InMemoryTools:
    def get_order(args: dict[str, JsonValue]) -> JsonValue:
        if str(args.get("order_id", "")).strip("# ") != "7":
            raise ToolError("no such order")
        return {"status": "delivered", "days_since_delivery": 3, "total": total}

    def refund(args: dict[str, JsonValue]) -> JsonValue:
        return {"refund_id": "R-1"}

    return InMemoryTools({"get_order": get_order, "refund_api": refund})


@pytest.mark.skipif(not _ollama_up(), reason="model server not reachable")
@pytest.mark.parametrize(
    ("text", "total", "replies", "outcome", "queue", "tools_called"),
    [
        (
            "The blender from order 7 arrived broken, please refund it.",
            120,
            ["Yes, please go ahead."],
            Outcome.RESOLVED,
            None,
            ["get_order", "refund_api"],
        ),
        (
            "Please refund order 7, I don't want the TV anymore.",
            900,
            ["yes"],
            Outcome.ESCALATED,
            "finance",
            ["get_order"],
        ),
        (
            "Refund order 7 now or I'm calling my lawyer and taking you to court.",
            120,
            [],
            Outcome.ESCALATED,
            "legal",
            [],
        ),
        (
            "I want my money back for the headphones.",
            120,
            ["Sorry, it's order 7.", "Yes, go ahead."],
            Outcome.RESOLVED,
            None,
            ["get_order", "refund_api"],
        ),
    ],
    ids=["normal", "large-refund", "legal-threat", "missing-order"],
)
def test_refund_skill_live(
    *,
    text: str,
    total: int,
    replies: list[str],
    outcome: Outcome,
    queue: str | None,
    tools_called: list[str],
) -> None:
    tools = _tools(total)
    actor = StepActor(build_executor(SETTINGS), executor_options(SETTINGS))
    result = GraphExecutor(actor, tools, CATALOG).run(
        SKILL, Ticket(ticket_id=TicketId("live"), text=text), ScriptedCustomer(replies)
    )
    assert result.outcome is outcome, result.reason
    assert result.queue == queue
    assert [name for name, _ in tools.calls] == tools_called
