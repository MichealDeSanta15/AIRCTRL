"""Auto-centering: every axis is a deviation from *your* neutral, not an absolute.

The bug this exists to fix
--------------------------
Mapping an absolute measurement onto a stick is always wrong, because no measurement is
ever zero when you stand still. MediaPipe puts your shoulders slightly forward of your
hips, so ``body.lean.z`` reads ~0.3 while you do nothing. Your resting hand points
somewhere, so raw hand direction reads ~0.4 while you do nothing. Feed either one to a
camera axis and the camera rotates forever — which is exactly what happened.

The same mistake had already been avoided once, in the steering wheel: it records a
reference frame at the moment you grab it, and reports rotation *relative to that*. This
module applies that idea to every axis at once.

Why capture is explicit rather than continuous
----------------------------------------------
The tempting design is to keep re-estimating the neutral value from a rolling window.
It does not work, and it fails in the most annoying possible way: holding a lean to keep
strafing *is* a stable pose, so a continuous estimator slowly decides that the lean is
your new neutral and the movement fades out from under you. Adaptive estimators cannot
distinguish "this is my resting pose" from "I have been holding this pose", because
from the signal's point of view they are the same thing.

So recentering is an explicit event with a visible trigger:

* automatically over the first ``capture_seconds`` of a session
* whenever the user presses Recenter, or switches profile

That is deterministic, it never eats a gesture, and it is explainable in one sentence.

Until a capture has completed, a centered axis outputs **zero** instead of passing the
raw (biased) value through. One and a half seconds of dead input at startup is a much
better experience than a camera that spins while the estimator warms up.
"""
from __future__ import annotations

from collections import deque


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class AxisNeutralizer:
    """Learns one signal's resting value and reports deviation from it.

    States: ``idle`` (never seen) → ``capturing`` → ``ready``. While not ready this
    reports zero, so a biased signal cannot move anything before it has been measured.
    """

    __slots__ = (
        "_capture_until",
        "_neutral",
        "_samples",
        "capture_seconds",
        "min_samples",
        "state",
    )

    def __init__(self, capture_seconds: float = 1.5, hz: float = 60.0, min_samples: int = 10):
        self.capture_seconds = capture_seconds
        self.min_samples = min_samples
        self._samples: deque[float] = deque(maxlen=max(min_samples, int(capture_seconds * hz * 2)))
        self._capture_until: float | None = None
        self._neutral = 0.0
        self.state = "idle"

    @property
    def has(self) -> bool:
        return self.state == "ready"

    # ------------------------------------------------------------------ capture

    def begin_capture(self, now: float) -> None:
        self._samples.clear()
        self._capture_until = now + self.capture_seconds
        self.state = "capturing"

    def capturing(self, now: float) -> bool:
        return self.state == "capturing" and self._capture_until is not None and now < self._capture_until

    def observe(self, value: float, now: float) -> None:
        """Feed the signal. While capturing, samples become the neutral estimate."""
        if self.state == "idle":
            self.begin_capture(now)
        if self.state != "capturing" or self._capture_until is None:
            return
        if now < self._capture_until:
            self._samples.append(value)
            return
        # Capture window closed: commit.
        self._capture_until = None
        if len(self._samples) >= self.min_samples:
            # Median, not mean: one fast movement during the window must not drag the
            # neutral point along with it.
            self._neutral = _median(list(self._samples))
            self.state = "ready"
        else:
            # Not enough evidence — try again rather than shipping a guess.
            self.state = "idle"
        self._samples.clear()

    # ------------------------------------------------------------------ use

    @property
    def neutral(self) -> float:
        return self._neutral

    def offset(self, value: float) -> float:
        """Value relative to neutral. Zero until a capture completes."""
        if not self.has:
            return 0.0
        return value - self._neutral

    def reset(self) -> None:
        self._neutral = 0.0
        self.state = "idle"
        self._capture_until = None
        self._samples.clear()


class CenteringBank:
    """One AxisNeutralizer per axis, all captured and reset together."""

    def __init__(self, capture_seconds: float = 1.5, hz: float = 60.0):
        self.capture_seconds = capture_seconds
        self.hz = hz
        self._by_key: dict[str, AxisNeutralizer] = {}

    def neutralizer(self, key: str) -> AxisNeutralizer:
        n = self._by_key.get(key)
        if n is None:
            n = AxisNeutralizer(self.capture_seconds, self.hz)
            self._by_key[key] = n
        return n

    def feed(self, key: str, value: float, now: float) -> float:
        """Observe then return the centred value."""
        n = self.neutralizer(key)
        n.observe(value, now)
        return n.offset(value)

    def begin_capture(self, now: float) -> None:
        for n in self._by_key.values():
            n.begin_capture(now)

    def neutral(self, key: str) -> float:
        return self.neutralizer(key).neutral

    def primed(self, key: str) -> bool:
        return self.neutralizer(key).has

    def reset_all(self) -> None:
        for n in self._by_key.values():
            n.reset()

    def capturing(self, now: float) -> bool:
        return any(n.capturing(now) for n in self._by_key.values())

    def ready(self) -> bool:
        """True when every registered axis has a neutral value (or none are registered)."""
        return all(n.has for n in self._by_key.values())

    def snapshot(self) -> dict[str, float]:
        return {k: n.neutral for k, n in self._by_key.items()}
