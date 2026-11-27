import pytest

from sslcs.application.budget import BudgetExceededError, BudgetMeter, TaskUsage
from sslcs.ports.llm import Usage

USAGE = Usage(input_tokens=100, output_tokens=10, cost_usd=0.25)


def test_records_per_task() -> None:
    meter = BudgetMeter()
    meter.record("induce", USAGE, cached=False)
    meter.record("induce", USAGE, cached=False)
    meter.record("induce", USAGE, cached=True)
    meter.record("repair", Usage(output_tokens=1), cached=False)
    summary = meter.summary()
    assert summary["induce"] == TaskUsage(
        calls=2,
        cached_calls=1,
        usage=Usage(input_tokens=200, output_tokens=20, cost_usd=0.5),
        cached_usage=USAGE,
    )
    assert summary["induce"].total_usage.cost_usd == 0.75
    assert summary["repair"].calls == 1
    assert meter.calls == 3
    assert meter.cost_usd == 0.5


def test_call_limit() -> None:
    meter = BudgetMeter(max_calls=2)
    for _ in range(2):
        meter.check()
        meter.record("t", USAGE, cached=False)
    with pytest.raises(BudgetExceededError, match="call limit"):
        meter.check()


def test_cost_limit() -> None:
    meter = BudgetMeter(max_cost_usd=0.5)
    meter.record("t", USAGE, cached=False)
    meter.check()
    meter.record("t", USAGE, cached=False)
    with pytest.raises(BudgetExceededError, match="cost limit"):
        meter.check()


def test_cached_calls_are_free() -> None:
    meter = BudgetMeter(max_calls=1)
    for _ in range(5):
        meter.record("t", USAGE, cached=True)
    meter.check()
