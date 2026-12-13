"""Signal filters: One-Euro for jitter/lag tradeoff, EMA, and velocity extrapolation.

One-Euro (Casiez et al. 2012) is the reason this project feels responsive: a fixed
low-pass either jitters when you hold still or lags when you swing. One-Euro adapts
its cutoff to speed, giving both a still hand and a fast hand.
"""
from __future__ import annotations

import math


class OneEuro:
    """1€ filter for a scalar."""

    __slots__ = ("_dx", "_t", "_x", "beta", "d_cutoff", "min_cutoff")

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.08, d_cutoff: float = 2.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x = None
        self._dx = 0.0
        self._t = None

    def __call__(self, x: float, ts: float) -> float:
        if self._t is None:
            self._t = ts
            self._x = x
            return x

        dt = ts - self._t
        if dt <= 1e-6:
            return float(self._x or 0.0)
        dt = min(dt, 0.25)  # after a stall, don't over-smooth

        dx = (x - (self._x or 0.0)) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx

        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * (self._x or 0.0)
        self._t = ts
        return self._x

    @property
    def velocity(self) -> float:
        return self._dx


class Ema:
    """Plain exponential moving average, used for confidence and display only."""

    __slots__ = ("_v", "alpha")

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self._v: float | None = None

    def __call__(self, x: float) -> float:
        if self._v is None:
            self._v = x
        else:
            self._v = self.alpha * x + (1 - self.alpha) * self._v
        return self._v

    @property
    def value(self) -> float:
        return 0.0 if self._v is None else self._v


class Extrapolator:
    """Predict `horizon` seconds ahead from the current velocity.

    Used when a new frame is late: instead of freezing the output, we coast along the
    last known velocity so the pad never snaps to centre mid-swing.
    """

    __slots__ = ("_last", "_v", "horizon", "max_lead")

    def __init__(self, horizon: float = 0.035, max_lead: float = 0.25):
        self.horizon = horizon
        self.max_lead = max_lead
        self._last = 0.0
        self._v = 0.0

    def update(self, value: float, velocity: float) -> float:
        self._last = value
        self._v = velocity
        lead = max(-self.max_lead, min(self.max_lead, velocity * self.horizon))
        return value + lead

    @property
    def value(self) -> float:
        return self._last
