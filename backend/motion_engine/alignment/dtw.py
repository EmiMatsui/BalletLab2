"""Dynamic time warping: find which moments of two performances belong together.

Both performances are arrays with one row per frame and one column per measurement. The caller picks
measurements that can be compared and brings them to a common scale. The result says how the moments
line up and how much they differ. It does not say which performance is better.

Rules, the same here and in the plain version in `baseline`:

- The difference between two frames is the root mean square over the measurements both have. A pair
  that shares too few is never matched.
- A step forward in one performance counts its pair once, and a step in both counts it twice. The
  total weight is then the number of frames, whatever the path, so `distance` is a true average.
- First matches first and last matches last.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Indices = NDArray[np.int64]

_BOTH: Final = 0
_ONLY_A: Final = 1
_ONLY_B: Final = 2


class Failure(StrEnum):
    """Why two performances could not be lined up."""

    NOT_ENOUGH_DATA = "not_enough_data"
    """Fewer than two frames with enough measurements in one of the performances."""
    NO_PATH = "no_path"
    """No way from start to end: long missing parts, nothing measured in both, or a small window."""
    TOO_LARGE = "too_large"
    """More pairs of frames than allowed. Use shorter recordings or a smaller window."""


@dataclass(frozen=True)
class AlignmentSettings:
    """Starting values, not tuned on real dance clips."""

    window: float | None = 0.2
    """Largest allowed difference in relative time, where 0 is the start and 1 the end of each
    recording. None allows any."""
    min_shared: float = 0.5
    """Share of the measurements that a frame, and a pair of frames, must have."""
    max_cells: int = 50_000_000
    """Most pairs of frames to compare. Finding the path needs one byte for each."""

    def __post_init__(self) -> None:
        if self.window is not None and not 0 < self.window <= 1:
            raise ValueError("window must be above 0 and at most 1")
        if not 0 < self.min_shared <= 1:
            raise ValueError("min_shared must be above 0 and at most 1")
        if self.max_cells < 1:
            raise ValueError("max_cells must be positive")


@dataclass(frozen=True, eq=False)
class Performance:
    """Measurements over time. NaN where missing."""

    values: Array
    """Shape (frames, measurements)."""
    timestamps_ms: Array

    def __post_init__(self) -> None:
        if self.values.ndim != 2 or not self.values.shape[1]:
            raise ValueError("values need one row per frame and at least one measurement")
        if self.timestamps_ms.shape != self.values.shape[:1]:
            raise ValueError("values and timestamps must have the same length")
        if np.isinf(self.values).any():
            raise ValueError("values must not be infinite")
        if not np.isfinite(self.timestamps_ms).all() or (np.diff(self.timestamps_ms) <= 0).any():
            raise ValueError("timestamps must increase")


@dataclass(frozen=True, eq=False)
class Alignment:
    """Has a distance exactly when it has no failure."""

    distance: float | None
    """Average difference per frame, in the unit of the measurements. Lower is more alike. It is
    not a probability or a score."""
    path: Indices | None
    """Matched frame numbers, shape (pairs, 2). None when it was not asked for."""
    shared: float | None
    """Average share of measurements that both frames of a pair had. Needs the path."""
    used_a: float
    """Share of the frames of A that had enough measurements to take part."""
    used_b: float
    cells: int
    """Pairs of frames inside the window."""
    failure: Failure | None = None

    def __post_init__(self) -> None:
        if (self.distance is None) != (self.failure is not None):
            raise ValueError("an alignment has either a distance or a failure")


@dataclass(frozen=True, eq=False)
class Prepared:
    """The frames of one performance that can take part."""

    values: Array
    valid: NDArray[np.bool_]
    relative_time: Array
    """From 0 at the start of the recording to 1 at its end, not at the first usable frame."""
    frames: Indices
    """Where each row came from."""

    @property
    def count(self) -> int:
        return len(self.frames)


def prepare(performance: Performance, min_shared: float) -> Prepared:
    """Leave out frames that could not match anything, so a short gap does not block the path."""
    valid = np.isfinite(performance.values)
    frames = np.flatnonzero(enough(valid.sum(axis=1), valid.shape[1], min_shared))
    times = performance.timestamps_ms
    if times.size < 2:
        relative = np.zeros(times.shape)
    else:
        relative = (times - times[0]) / (times[-1] - times[0])
    return Prepared(
        values=performance.values[frames],
        valid=valid[frames],
        relative_time=relative[frames],
        frames=frames,
    )


def enough(shared: NDArray[Any], measurements: int, min_shared: float) -> NDArray[np.bool_]:
    result: NDArray[np.bool_] = shared >= min_shared * measurements - 1e-9
    return result


def _window_bounds(a: Prepared, b: Prepared, window: float | None) -> tuple[Indices, Indices]:
    """First and last row of A on each diagonal, where row + column is constant.

    Along a diagonal the difference in time only grows, so the allowed rows are neighbors. From one
    diagonal to the next, both ends move by at most one row, so no search is needed.
    """
    rows, columns = a.count, b.count
    diagonal = np.arange(rows + columns - 1)
    first, last = np.maximum(0, diagonal - columns + 1), np.minimum(rows - 1, diagonal)
    if window is None:
        return first, last
    time_a, time_b = a.relative_time.tolist(), b.relative_time.tolist()
    low, high = 0, -1
    for d in range(len(diagonal)):
        low, end = max(low, int(first[d])), int(last[d])
        while low <= end and time_a[low] - time_b[d - low] < -window:
            low += 1
        high = min(high + 1, end)
        while high >= low and time_a[high] - time_b[d - high] > window:
            high -= 1
        high = max(high, low - 1)
        first[d], last[d] = low, high
    return first, last


def align(
    a: Performance,
    b: Performance,
    settings: AlignmentSettings | None = None,
    *,
    with_path: bool = True,
) -> Alignment:
    """Line up two performances. Without the path, memory grows only with their length."""
    settings = settings or AlignmentSettings()
    measurements = a.values.shape[1]
    if b.values.shape[1] != measurements:
        raise ValueError("both performances need the same measurements")
    left, right = prepare(a, settings.min_shared), prepare(b, settings.min_shared)
    used_a = left.count / max(1, len(a.values))
    used_b = right.count / max(1, len(b.values))

    def failed(reason: Failure, cells: int = 0) -> Alignment:
        return Alignment(None, None, None, used_a, used_b, cells, reason)

    if min(left.count, right.count) < 2:
        return failed(Failure.NOT_ENOUGH_DATA)
    if settings.window is None and left.count * right.count > settings.max_cells:
        return failed(Failure.TOO_LARGE, left.count * right.count)
    first, last = _window_bounds(left, right, settings.window)
    cells = int((last - first + 1).sum())
    if cells > settings.max_cells:
        return failed(Failure.TOO_LARGE, cells)

    total, steps = _fill(left, right, first, last, settings.min_shared, with_path)
    if not np.isfinite(total):
        return failed(Failure.NO_PATH, cells)
    distance = total / (left.count + right.count)
    if not with_path:
        return Alignment(distance, None, None, used_a, used_b, cells)
    path = _trace(steps, first, left.count, right.count)
    both = left.valid[path[:, 0]] & right.valid[path[:, 1]]
    pairs = np.column_stack([left.frames[path[:, 0]], right.frames[path[:, 1]]])
    return Alignment(distance, pairs, float(both.mean()), used_a, used_b, cells)


def _fill(
    a: Prepared, b: Prepared, first: Indices, last: Indices, min_shared: float, with_path: bool
) -> tuple[float, list[NDArray[np.uint8]]]:
    """Total cost of the best path, and how each pair was reached.

    All pairs on one diagonal depend only on the two diagonals before it, so each diagonal is
    computed at once, and only three of them are in memory.
    """
    rows, columns = a.count, b.count
    measurements = a.values.shape[1]
    complete = bool(a.valid.all() and b.valid.all())
    # B runs backwards along a diagonal. Reversed, both sides are plain slices.
    values_a, values_b = np.nan_to_num(a.values), np.nan_to_num(b.values)[::-1].copy()
    mask_a, mask_b = a.valid.astype(np.float64), b.valid[::-1].astype(np.float64)

    # Row i is stored at i + 1, so that row -1 exists and is unreachable.
    before, previous, current = (np.full(rows + 1, np.inf) for _ in range(3))
    steps: list[NDArray[np.uint8]] = []
    for d, (low, high) in enumerate(zip(first.tolist(), last.tolist(), strict=True)):
        current.fill(np.inf)
        reached = np.zeros(max(0, high - low + 1), dtype=np.uint8)
        if high >= low:
            in_a = slice(low, high + 1)
            in_b = slice(columns - 1 - d + low, columns - d + high)
            difference = values_a[in_a] - values_b[in_b]
            if complete:
                cost = np.sqrt(np.einsum("ij,ij->i", difference, difference) / measurements)
            else:
                both = mask_a[in_a] * mask_b[in_b]
                shared = both.sum(axis=1)
                squares = np.einsum("ij,ij,ij->i", difference, difference, both)
                cost = np.sqrt(squares / np.maximum(shared, 1))
                cost[~enough(shared, measurements, min_shared)] = np.inf
            if d == 0:
                current[1] = 2 * cost[0]
            else:
                by_both = before[low : high + 1] + 2 * cost
                by_a = previous[low : high + 1] + cost
                by_b = previous[low + 1 : high + 2] + cost
                best = np.minimum(by_both, np.minimum(by_a, by_b))
                current[low + 1 : high + 2] = best
                if with_path:
                    # Equal costs prefer moving in both, so still parts are not stretched.
                    reached[by_a == best] = _ONLY_A
                    reached[(by_b == best) & (by_a != best)] = _ONLY_B
                    reached[by_both == best] = _BOTH
        if with_path:
            steps.append(reached)
        before, previous, current = previous, current, before
    return float(previous[rows]), steps


def _trace(steps: list[NDArray[np.uint8]], first: Indices, rows: int, columns: int) -> Indices:
    """Walk back from the last pair to the first."""
    i, j = rows - 1, columns - 1
    path = [(i, j)]
    while i or j:
        step = steps[i + j][i - first[i + j]]
        i -= step != _ONLY_B
        j -= step != _ONLY_A
        path.append((i, j))
    return np.array(path[::-1], dtype=np.int64)
