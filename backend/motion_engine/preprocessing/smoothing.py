"""Reduce landmark jitter.

LowPass and OneEuro use only the current and earlier frames, so they are safe for live use. The
two-pass filter also looks ahead, which removes the delay, and is for recorded video only.

Missing points stay missing, and a filter starts again after a pause.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from motion_engine.preprocessing.normalize import MotionArrays, MotionSpace, body_scale

Array = NDArray[np.float64]

MAX_GAP_MS: Final = 100.0


class Smoother(Protocol):
    """Filters all landmarks of one frame at a time. Holds state between frames."""

    def update(self, points: Array, timestamp_ms: float) -> Array:
        """`points` has shape (landmarks, dimensions), with NaN for missing points."""
        ...


def _weight(cutoff_hz: Array | float, seconds: Array) -> Array:
    """How much of the new value to use, from 0 to 1. Adapts to uneven frame timing."""
    smoothing_seconds = 1 / (2 * np.pi * np.asarray(cutoff_hz))
    weight: Array = seconds / (seconds + smoothing_seconds)
    return weight


class _State:
    """The last output for each landmark, forgotten after a pause."""

    def __init__(self) -> None:
        self.output: Array | None = None
        self._time_ms: Array | None = None

    def advance(self, points: Array, timestamp_ms: float) -> tuple[Array, Array, Array]:
        """Return the previous output, the seconds since then, and which points can continue."""
        if self.output is None or self._time_ms is None:
            self.output = np.full(points.shape, np.nan)
            self._time_ms = np.full(len(points), -np.inf)
        present = np.isfinite(points).all(axis=1)
        elapsed = timestamp_ms - self._time_ms
        if (elapsed <= 0).any():
            raise ValueError("timestamps must increase")
        continues = present & (elapsed <= MAX_GAP_MS)
        self._time_ms = np.where(present, timestamp_ms, self._time_ms)
        return self.output, np.where(continues, elapsed, np.nan)[:, np.newaxis] / 1000, continues

    def store(self, points: Array, filtered: Array, continues: Array) -> Array:
        assert self.output is not None
        result = np.where(continues[:, np.newaxis], filtered, points)
        present = np.isfinite(points).all(axis=1, keepdims=True)
        self.output = np.where(present, result, self.output)
        return result


class LowPass:
    """A first-order filter with a fixed cutoff. Lower cutoffs are smoother but slower."""

    def __init__(self, cutoff_hz: float) -> None:
        if cutoff_hz <= 0:
            raise ValueError("the cutoff must be positive")
        self._cutoff = cutoff_hz
        self._state = _State()

    def update(self, points: Array, timestamp_ms: float) -> Array:
        previous, seconds, continues = self._state.advance(points, timestamp_ms)
        filtered = previous + _weight(self._cutoff, seconds) * (points - previous)
        return self._state.store(points, filtered, continues)


class OneEuro:
    """Smooths strongly when a point is slow and weakly when it is fast.

    Casiez, Roussel and Vogel, "1 Euro Filter" (CHI 2012). One cutoff is used for all axes of a
    landmark, from its overall speed, so the result does not depend on the direction of movement.
    """

    def __init__(
        self, min_cutoff_hz: float, beta: float, *, unit: float = 1.0, speed_cutoff_hz: float = 1.0
    ) -> None:
        """`beta` is per torso length per second. `unit` is the torso length in the input's unit."""
        if min(min_cutoff_hz, unit, speed_cutoff_hz) <= 0 or beta < 0:
            raise ValueError("cutoffs and unit must be positive, and beta must not be negative")
        self._min_cutoff = min_cutoff_hz
        self._beta = beta / unit
        self._speed_cutoff = speed_cutoff_hz
        self._state = _State()
        self._velocity: Array | None = None

    def update(self, points: Array, timestamp_ms: float) -> Array:
        previous, seconds, continues = self._state.advance(points, timestamp_ms)
        if self._velocity is None:
            self._velocity = np.zeros(points.shape)
        measured = (points - previous) / seconds
        velocity = self._velocity + _weight(self._speed_cutoff, seconds) * (
            measured - self._velocity
        )
        speed = np.linalg.norm(velocity, axis=1, keepdims=True)
        filtered = previous + _weight(self._min_cutoff + self._beta * speed, seconds) * (
            points - previous
        )
        # A point that starts or restarts has no known speed. A missing point keeps its last one.
        present = np.isfinite(points).all(axis=1)
        restarts = present & ~continues
        keep = np.where(continues[:, np.newaxis], velocity, self._velocity)
        self._velocity = np.where(restarts[:, np.newaxis], 0.0, keep)
        return self._state.store(points, filtered, continues)


def run_causal(smoother: Smoother, positions: Array, timestamps_ms: Array) -> Array:
    """Filter frames in order, exactly as a live session would."""
    return np.array(
        [smoother.update(p, float(t)) for p, t in zip(positions, timestamps_ms, strict=True)]
    ).reshape(positions.shape)


def run_two_pass(cutoff_hz: float, positions: Array, timestamps_ms: Array) -> Array:
    """Filter forward and then backward, so that the two delays cancel out."""
    forward = run_causal(LowPass(cutoff_hz), positions, timestamps_ms)
    backward = run_causal(LowPass(cutoff_hz), forward[::-1], -timestamps_ms[::-1])
    return backward[::-1].copy()


@dataclass(frozen=True)
class Smoothing:
    """A named choice of filter, recorded with the results."""

    name: str
    apply: Callable[[Array, Array, float], Array]
    """Takes positions, timestamps and the torso length in the unit of the positions."""


def low_pass(cutoff_hz: float) -> Smoothing:
    return Smoothing(
        f"low_pass({cutoff_hz:g} Hz)", lambda p, t, unit: run_causal(LowPass(cutoff_hz), p, t)
    )


def one_euro(min_cutoff_hz: float, beta: float) -> Smoothing:
    return Smoothing(
        f"one_euro({min_cutoff_hz:g} Hz, beta {beta:g})",
        lambda p, t, unit: run_causal(OneEuro(min_cutoff_hz, beta, unit=unit), p, t),
    )


def two_pass(cutoff_hz: float) -> Smoothing:
    return Smoothing(
        f"two_pass({cutoff_hz:g} Hz)", lambda p, t, unit: run_two_pass(cutoff_hz, p, t)
    )


LIVE_SMOOTHING: Final = one_euro(0.5, 2)
"""Best live setting in E02. Use it for speeds and cues, not for exact positions or peaks, which are
more accurate without smoothing. See docs/decisions/0008."""


def smooth(motion: MotionArrays, smoothing: Smoothing) -> MotionArrays:
    """Smooth landmark positions before they are made relative to the body."""
    if motion.space not in (MotionSpace.CAMERA_2D, MotionSpace.MODEL_3D):
        raise ValueError(
            "smooth before converting to body space, so that hip jitter is reduced too"
        )
    if motion.smoothing is not None:
        raise ValueError(f"already smoothed with {motion.smoothing}")
    positions = smoothing.apply(motion.positions, motion.timestamps_ms, body_scale(motion) or 1.0)
    return replace(motion, positions=positions, smoothing=smoothing.name)
