"""Scoring of τ³-bench runs in which every trial counts.

τ³-bench excludes "infrastructure errors" from its metrics, including empty or invalid model
replies. Here each trial is one of:

* ``scored``: the run finished; success iff the reward is 1;
* ``failure``: an infrastructure error that was not a connection problem; counts as failed;
* ``connection``: the service could not be reached; reported as missing, to be rerun.

pass^k uses τ³-bench's estimator, comb(successes, k) / comb(trials, k). Results are read from the
saved JSON, so τ³-bench is not imported.
"""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

from sslcs.domain.base import Frozen

INFRASTRUCTURE_ERROR: Final = "infrastructure_error"
CONNECTION_MARKERS: Final = (
    "apiconnectionerror",
    "connection refused",
    "connection reset",
    "connection error",
    "can't reach the api server",
    "enotfound",
    "timed out",
    "timeout",
    "ratelimiterror",
    "rate limit",
    "serviceunavailable",
    "service unavailable",
    "internalservererror",
    "bad gateway",
)
"""Lower-case fragments of errors that mean the service could not be reached (rerun)."""

type Kind = Literal["scored", "failure", "connection"]


class TrialScore(Frozen):
    task_id: str
    trial: int
    kind: Kind
    reward: float | None
    success: bool
    termination: str
    error: str = ""


def is_successful(reward: float) -> bool:
    """τ³-bench's rule: the reward is 1 (within 1e-6)."""
    return (1 - 1e-6) <= reward <= (1 + 1e-6)


def is_connection_error(error: str) -> bool:
    lowered = error.lower()
    return any(marker in lowered for marker in CONNECTION_MARKERS)


def score_trial(simulation: Mapping[str, Any]) -> TrialScore:
    """One simulation from τ³-bench's results JSON."""
    termination = str(simulation.get("termination_reason") or "")
    info: Mapping[str, Any] = simulation.get("info") or {}
    error = str(info.get("error") or "")
    reward_info: Mapping[str, Any] | None = simulation.get("reward_info")
    reward = None if reward_info is None else float(reward_info.get("reward") or 0.0)
    kind: Kind = "scored"
    if termination == INFRASTRUCTURE_ERROR:
        kind = "connection" if is_connection_error(error) else "failure"
        reward = None if kind == "connection" else 0.0
    elif reward is None:
        reward = 0.0  # finished but never evaluated: not a success
    return TrialScore(
        task_id=str(simulation["task_id"]),
        trial=int(simulation.get("trial") or 0),
        kind=kind,
        reward=reward,
        success=reward is not None and is_successful(reward),
        termination=termination,
        error=error,
    )


def pass_hat_k(trials: int, successes: int, k: int) -> float:
    if trials < k:
        raise ValueError(f"number of trials {trials} is less than k {k}")
    return math.comb(successes, k) / math.comb(trials, k)


class TaskScore(Frozen):
    task_id: str
    trials: int
    """Trials that count (connection failures excluded)."""
    successes: int
    missing: int
    """Trials lost to connection problems (rerun them)."""


class TauScore(Frozen):
    tasks: tuple[TaskScore, ...]
    trials_per_task: int
    """The smallest number of counted trials of any task (pass^k is defined up to this k)."""
    pass_hat: dict[int, float]
    """pass^k for k = 1..trials_per_task, mean over tasks."""
    failures: int
    """Trials that failed as "infrastructure errors" but were the agent's or model's fault."""
    missing: int


def summarize(trials: Sequence[TrialScore]) -> TauScore:
    by_task: dict[str, list[TrialScore]] = defaultdict(list)
    for t in trials:
        by_task[t.task_id].append(t)
    tasks = tuple(
        TaskScore(
            task_id=task_id,
            trials=sum(t.kind != "connection" for t in ts),
            successes=sum(t.success for t in ts),
            missing=sum(t.kind == "connection" for t in ts),
        )
        for task_id, ts in sorted(by_task.items())
    )
    k_max = min((t.trials for t in tasks), default=0)
    pass_hat = {
        k: round(sum(pass_hat_k(t.trials, t.successes, k) for t in tasks) / len(tasks), 4)
        for k in range(1, k_max + 1)
    }
    return TauScore(
        tasks=tasks,
        trials_per_task=k_max,
        pass_hat=pass_hat,
        failures=sum(t.kind == "failure" for t in trials),
        missing=sum(t.missing for t in tasks),
    )


def score_results(results: Mapping[str, Any]) -> tuple[list[TrialScore], TauScore]:
    """Score τ³-bench's saved results (``Results`` as JSON)."""
    simulations: Sequence[Mapping[str, Any]] = results.get("simulations") or []
    trials = [score_trial(s) for s in simulations]
    return trials, summarize(trials)
