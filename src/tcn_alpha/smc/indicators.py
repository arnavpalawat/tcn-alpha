"""Causal incremental indicators (the bars layer carries no ATR column)."""

from __future__ import annotations


class ATR:
    """Wilder ATR(n) on mid prices. `value` is the ATR as of the LAST bar fed, i.e. before the next
    bar is processed: this is exactly ATR[t-1] when read before `update` for bar t (spec §1).
    Seed: the simple mean of the first n true ranges; None until then. TR of the first bar is high-low.
    """

    def __init__(self, n: int = 14) -> None:
        self.n = n
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> None:
        pc = self._prev_close
        tr = high - low if pc is None else max(high - low, abs(high - pc), abs(low - pc))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) == self.n:
                self.value = sum(self._seed) / self.n
        else:
            self.value += (tr - self.value) / self.n
