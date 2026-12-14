"""Shared wall-clock and optional agent-call limits for recipe runs."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from .clock import SuspendAwareTimer
from .exceptions import RecipeFailure
from .validation import bounded_timeout, is_positive_number


class BudgetExceeded(RecipeFailure):
    """Raised when a recipe exhausts its wall-clock or agent-call budget."""


@dataclass(frozen=True)
class Budget:
    max_agent_calls: int | None
    max_wall_seconds: float

    def __post_init__(self) -> None:
        if self.max_agent_calls is not None and not is_positive_number(
            self.max_agent_calls, integral=True
        ):
            raise ValueError("max_agent_calls must be a positive integer or None")
        if not is_positive_number(self.max_wall_seconds, finite=True):
            raise ValueError("max_wall_seconds must be positive and finite")

    @staticmethod
    def remaining_wall_seconds() -> float:
        """Return the active run's effective time left, including suspension."""
        from .trace import current

        ctx = current()
        if ctx is None or ctx.budget_state is None:
            raise RecipeFailure("remaining wall time requires an active budgeted recipe run")
        return ctx.budget_state.remaining_wall_seconds()


@dataclass
class BudgetState:
    budget: Budget
    attempted_calls: int = 0
    _timer: SuspendAwareTimer = field(default_factory=SuspendAwareTimer.start, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def charge_attempt(self) -> None:
        with self._lock:
            self.check_wall()
            limit = self.budget.max_agent_calls
            if limit is not None and self.attempted_calls >= limit:
                raise BudgetExceeded(
                    f"agent-call budget exhausted ({self.budget.max_agent_calls} attempts)"
                )
            self.attempted_calls += 1

    def remaining_wall_seconds(self) -> float:
        return self.budget.max_wall_seconds - self._timer.elapsed()

    def check_wall(self) -> float:
        remaining = self.remaining_wall_seconds()
        if remaining <= 0:
            raise BudgetExceeded(f"wall-clock budget exhausted ({self.budget.max_wall_seconds:g}s)")
        return remaining

    def process_timeout(self, configured: float) -> float:
        """Never start a process after the shared deadline or extend its local limit."""
        return bounded_timeout(configured, self.check_wall())
