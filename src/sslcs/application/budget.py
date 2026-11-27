"""Teacher usage accounting per task, with optional hard limits."""

import threading

from sslcs.domain.base import Frozen
from sslcs.ports.llm import LLMError, Usage


class BudgetExceededError(LLMError):
    pass


class TaskUsage(Frozen):
    calls: int = 0
    """Calls actually made to the teacher in this run."""
    cached_calls: int = 0
    """Answers replayed from the cache instead of calling the teacher."""
    usage: Usage = Usage()
    """Usage of the calls made in this run (what this run spent)."""
    cached_usage: Usage = Usage()
    """Original usage of the replayed answers (what producing them cost when first made)."""

    @property
    def total_usage(self) -> Usage:
        """Everything it took to produce this run's answers, whether made now or replayed."""
        return self.usage + self.cached_usage


class BudgetMeter:
    """Mutable counter owned by one pipeline run. Cached calls are free and never limited.

    Thread-safe. With concurrent callers the limits are soft: calls already in flight when a
    limit is reached still complete (at most ``workers - 1`` extra calls).
    """

    def __init__(self, max_calls: int | None = None, max_cost_usd: float | None = None) -> None:
        self._max_calls = max_calls
        self._max_cost_usd = max_cost_usd
        self._tasks: dict[str, TaskUsage] = {}
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        with self._lock:
            return sum(t.calls for t in self._tasks.values())

    @property
    def cost_usd(self) -> float:
        with self._lock:
            return self._cost()

    def _cost(self) -> float:
        return sum(t.usage.cost_usd or 0.0 for t in self._tasks.values())

    def check(self) -> None:
        """Raise if another (uncached) call would exceed a limit."""
        with self._lock:
            self._check()

    def _check(self) -> None:
        calls = sum(t.calls for t in self._tasks.values())
        if self._max_calls is not None and calls >= self._max_calls:
            raise BudgetExceededError(f"teacher call limit reached ({self._max_calls})")
        if self._max_cost_usd is not None and self._cost() >= self._max_cost_usd:
            raise BudgetExceededError(f"teacher cost limit reached (${self._max_cost_usd:.2f})")

    def record(self, task: str, usage: Usage, *, cached: bool) -> None:
        with self._lock:
            self._record(task, usage, cached=cached)

    def _record(self, task: str, usage: Usage, *, cached: bool) -> None:
        current = self._tasks.get(task, TaskUsage())
        if cached:
            self._tasks[task] = current.model_copy(
                update={
                    "cached_calls": current.cached_calls + 1,
                    "cached_usage": current.cached_usage + usage,
                }
            )
        else:
            self._tasks[task] = current.model_copy(
                update={"calls": current.calls + 1, "usage": current.usage + usage}
            )

    def summary(self) -> dict[str, TaskUsage]:
        with self._lock:
            return dict(self._tasks)
