import itertools
from typing import Any

import pytest

from sslcs.eval.tau_scoring import (
    is_connection_error,
    is_successful,
    pass_hat_k,
    score_results,
    score_trial,
    summarize,
)

EMPTY_REPLY = (
    "AssistantMessage must have either content or tool_calls. Got AssistantMessage\n"
    "is_final_chunk: True"
)


def _sim(task: str, trial: int, reward: float | None, *, error: str = "") -> dict[str, Any]:
    if error:
        return {
            "task_id": task,
            "trial": trial,
            "termination_reason": "infrastructure_error",
            "reward_info": None,
            "info": {"error": error},
        }
    return {
        "task_id": task,
        "trial": trial,
        "termination_reason": "user_stop",
        "reward_info": None if reward is None else {"reward": reward},
        "info": {},
    }


def test_trials_are_classified() -> None:
    assert score_trial(_sim("1", 0, 1.0)).success
    assert not score_trial(_sim("1", 0, 0.0)).success
    unevaluated = score_trial(_sim("1", 0, None))
    assert (unevaluated.kind, unevaluated.reward, unevaluated.success) == ("scored", 0.0, False)
    empty = score_trial(_sim("1", 0, None, error=EMPTY_REPLY))
    assert (empty.kind, empty.reward, empty.success) == ("failure", 0.0, False)
    network = score_trial(_sim("1", 1, None, error="litellm.APIConnectionError: refused"))
    assert (network.kind, network.reward, network.success) == ("connection", None, False)
    assert network.trial == 1


def test_connection_errors() -> None:
    for text in (
        "API Error: Can't reach the API server (ENOTFOUND)",
        "teacher timed out after 900s",
        "litellm.RateLimitError: slow down",
        "503 Service Unavailable",
    ):
        assert is_connection_error(text), text
    assert not is_connection_error(EMPTY_REPLY)
    assert not is_connection_error("KeyError: 'order_id'")


def test_summary_counts_failures_and_keeps_missing_trials_out() -> None:
    trials = [
        score_trial(_sim("a", 0, 1.0)),
        score_trial(_sim("a", 1, 1.0)),
        score_trial(_sim("b", 0, 1.0)),
        score_trial(_sim("b", 1, None, error=EMPTY_REPLY)),
        score_trial(_sim("c", 0, 0.0)),
        score_trial(_sim("c", 1, 1.0)),
        score_trial(_sim("c", 2, None, error="Timeout while calling the user model")),
    ]
    score = summarize(trials)
    by_task = {t.task_id: t for t in score.tasks}
    assert (by_task["b"].trials, by_task["b"].successes) == (2, 1)  # the failure counts
    assert (by_task["c"].trials, by_task["c"].missing) == (2, 1)
    assert (score.failures, score.missing, score.trials_per_task) == (1, 1, 2)
    # pass^1 = mean(1, 1/2, 1/2); pass^2 = mean(1, 0, 0)
    assert score.pass_hat == {1: round(2 / 3, 4), 2: round(1 / 3, 4)}


def test_score_results_reads_the_saved_json() -> None:
    trials, score = score_results({"simulations": [_sim("a", 0, 1.0), _sim("b", 0, 0.0)]})
    assert [t.task_id for t in trials] == ["a", "b"]
    assert score.pass_hat == {1: 0.5}
    empty_trials, empty = score_results({})
    assert empty_trials == []
    assert (empty.pass_hat, empty.trials_per_task) == ({}, 0)


def test_pass_hat_k_needs_enough_trials() -> None:
    with pytest.raises(ValueError, match="less than k 3"):
        pass_hat_k(2, 2, 3)


def test_identical_to_tau_bench() -> None:
    metrics: Any = pytest.importorskip("tau2.metrics.agent_metrics")
    for trials, k in itertools.product(range(1, 9), range(1, 9)):
        if k > trials:
            continue
        for successes in range(trials + 1):
            assert pass_hat_k(trials, successes, k) == metrics.pass_hat_k(trials, successes, k)
    for reward in (0.0, 0.5, 0.9999995, 1.0, 1.0000005, 1.1):
        assert is_successful(reward) == metrics.is_successful(reward)
