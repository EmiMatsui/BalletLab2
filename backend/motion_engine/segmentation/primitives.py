"""Find where measurements move, hold still or repeat.

The same rules apply to every joint and every movement. Nothing here knows about ballet steps.
Each moment of a track gets exactly one label, and UNKNOWN always comes with a reason.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.contracts.segments import Primitive, Reason, Repetition, Segment

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

# Starting values, not tuned on real dance clips.
SLOPE_WINDOW_MS: Final = 200.0
MAX_GAP_MS: Final = 100.0
"""Shorter gaps do not split a part. They still lower its coverage."""
MIN_MOVE_MS: Final = 100.0
MIN_HOLD_MS: Final = 300.0
MIN_BODY_COVERAGE: Final = 0.6
"""Share of tracks that must be holding before the whole body counts as holding."""
REPEAT_TOLERANCE: Final = 0.35
"""How much the size and timing of repetitions may differ from the typical one."""


@dataclass(frozen=True)
class Rules:
    """Movement starts at one speed and ends at a lower one, so labels do not flicker."""

    start_speed: float
    stop_speed: float
    min_change: float


ANGLE_RULES: Final = Rules(start_speed=30, stop_speed=12, min_change=10)
TRAVEL_RULES: Final = Rules(start_speed=0.3, stop_speed=0.12, min_change=0.15)
TURN_RULES: Final = Rules(start_speed=0.8, stop_speed=0.3, min_change=0.3)


@dataclass(frozen=True)
class Track:
    increase: Primitive
    decrease: Primitive
    rules: Rules


def track_for(series: FeatureSeries) -> Track | None:
    """How to read a metric, or None if it is not used for segmentation."""
    name = series.metric
    if series.unit is Unit.DEGREES and not series.circular and "minus" not in name:
        if name.endswith("_angle") or "_angle_to_" in name:
            return Track(Primitive.EXTENSION, Primitive.FLEXION, ANGLE_RULES)
        if name.endswith(("_leg_elevation", "_upper_arm_elevation")):
            return Track(Primitive.RAISING, Primitive.LOWERING, ANGLE_RULES)
    if name.startswith("hip_displacement_"):
        return Track(Primitive.TRANSLATION, Primitive.TRANSLATION, TRAVEL_RULES)
    if name == "shoulder_span":
        return Track(Primitive.TURNING, Primitive.TURNING, TURN_RULES)
    return None


def sliding_windows(timestamps_ms: Array, length_ms: float, step_ms: float) -> Iterator[slice]:
    """Windows of equal time, whatever the frame rate. A shorter remainder is left out."""
    if length_ms <= 0 or step_ms <= 0:
        raise ValueError("window length and step must be positive")
    if not timestamps_ms.size:
        return
    start, last = float(timestamps_ms[0]), float(timestamps_ms[-1])
    count = int((last - start - length_ms) // step_ms) + 1
    for index in range(max(0, count)):
        begin = start + index * step_ms
        low, high = np.searchsorted(timestamps_ms, [begin, begin + length_ms])
        yield slice(int(low), int(high))


def windowed_slope(timestamps_ms: Array, values: Array, window_ms: float) -> Array:
    """Change per second at each frame, from a line fitted to the frames around it.

    Much less sensitive to jitter than the difference between two frames, and without delay. It
    never uses values from the other side of a long gap. NaN without at least three values.
    """
    result = np.full(values.shape, np.nan)
    measured = np.flatnonzero(np.isfinite(values))
    if measured.size < 3:
        return result
    seconds, x = timestamps_ms[measured] / 1000, values[measured]
    breaks = np.flatnonzero(np.diff(seconds) * 1000 > MAX_GAP_MS) + 1
    for piece in np.split(np.arange(measured.size), breaks):
        # Centering keeps the running sums accurate in long recordings.
        t, v = seconds[piece] - seconds[piece].mean(), x[piece] - x[piece].mean()
        half = window_ms / 2000 + 1e-9
        if t.size < 3:
            continue
        # At the edges and at low frame rates, reach for the nearest three values.
        low = np.clip(np.searchsorted(t, t - half), 0, t.size - 3)
        high = np.maximum(np.searchsorted(t, t + half), low + 3)
        n = high - low

        def total(
            terms: Array, low: NDArray[np.int64] = low, high: NDArray[np.int64] = high
        ) -> Array:
            sums = np.concatenate([[0.0], np.cumsum(terms)])
            window: Array = sums[high] - sums[low]
            return window

        spread = n * total(t * t) - total(t) ** 2
        together = n * total(t * v) - total(t) * total(v)
        result[measured[piece]] = together / spread
    return result


def _runs(mask: Mask) -> list[tuple[int, int]]:
    """First and last index of each stretch of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in edges.reshape(-1, 2)]


def _bridge(mask: Mask, blocked: Mask, timestamps_ms: Array, max_gap_ms: float) -> Mask:
    """Join stretches of True separated by a short gap, unless the gap contains `blocked`."""
    joined = mask.copy()
    runs = _runs(mask)
    for (_, left), (right, _) in zip(runs, runs[1:], strict=False):
        short = timestamps_ms[right] - timestamps_ms[left] <= max_gap_ms
        if short and not blocked[left + 1 : right].any():
            joined[left:right] = True
    return joined


def _net_change(values: Array, first: int, last: int) -> float:
    inside = values[first : last + 1]
    measured = inside[np.isfinite(inside)]
    return float(measured[-1] - measured[0]) if measured.size else 0.0


def _fitted_change(slope: Array, timestamps_ms: Array, first: int, last: int) -> float:
    """Change according to the fitted slope, so that one noisy frame at an end cannot decide it."""
    inside = slope[first : last + 1]
    known = np.isfinite(inside)
    seconds = timestamps_ms[first : last + 1][known] / 1000
    speeds = inside[known]
    return float(np.sum((speeds[1:] + speeds[:-1]) / 2 * np.diff(seconds)))


def _drift(values: Array, first: int, last: int) -> float:
    """Difference between the start and end quarters, which averages out jitter."""
    inside = values[first : last + 1]
    measured = inside[np.isfinite(inside)]
    quarter = max(1, measured.size // 4)
    return float(measured[-quarter:].mean() - measured[:quarter].mean())


def segment_series(series: FeatureSeries, track: Track) -> list[Segment]:
    """Label every frame of one measurement."""
    times, values, rules = series.timestamps_ms, series.values, track.rules
    slope = windowed_slope(times, values, SLOPE_WINDOW_MS)
    moves: list[tuple[int, int, Primitive]] = []
    moving = np.zeros(values.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        for sign, label in ((1, track.increase), (-1, track.decrease)):
            active = _bridge(
                sign * slope >= rules.stop_speed,
                sign * slope <= -rules.stop_speed,
                times,
                MAX_GAP_MS,
            )
            for first, last in _runs(active):
                if (
                    np.nanmax(sign * slope[first : last + 1]) >= rules.start_speed
                    and times[last] - times[first] >= MIN_MOVE_MS
                    and sign * _fitted_change(slope, times, first, last) >= rules.min_change
                ):
                    moves.append((first, last, label))
                    moving[first : last + 1] = True

    still = np.isfinite(slope) & ~moving
    still = _bridge(still, moving, times, MAX_GAP_MS)
    parts: list[tuple[int, int, Primitive, Reason | None]] = [(*move, None) for move in moves]
    for first, last in _runs(still):
        if abs(_drift(values, first, last)) >= rules.min_change:
            parts.append((first, last, Primitive.UNKNOWN, Reason.SLOW_CHANGE))
        elif times[last] - times[first] < MIN_HOLD_MS:
            parts.append((first, last, Primitive.UNKNOWN, Reason.TOO_SHORT))
        else:
            parts.append((first, last, Primitive.HOLD, None))
    parts += [
        (first, last, Primitive.UNKNOWN, Reason.MISSING) for first, last in _runs(~moving & ~still)
    ]
    return [
        Segment(
            track=series.metric,
            label=label,
            start_ms=float(times[first]),
            end_ms=float(times[last]),
            first_index=first,
            last_index=last,
            coverage=float(np.isfinite(values[first : last + 1]).mean()),
            change=None if reason is Reason.MISSING else _net_change(values, first, last),
            reason=reason,
        )
        for first, last, label, reason in sorted(parts, key=lambda part: part[0])
    ]


def find_repetitions(segments: Sequence[Segment]) -> list[Repetition]:
    """Find movements that go the same way at least three times, with similar size and timing.

    Expects the segments of one track in order. Missing parts end a series of repetitions.
    """
    found: list[Repetition] = []
    for upward in (True, False):
        group: list[Segment] = []
        groups = [group]
        for segment in segments:
            if segment.reason is Reason.MISSING:
                group = []
                groups.append(group)
            elif segment.label not in (Primitive.HOLD, Primitive.UNKNOWN):
                if segment.change is not None and (segment.change > 0) == upward:
                    group.append(segment)
        found += [repeat for group in groups for repeat in _similar(group)]
    # Going up and coming back down are one repetition, so keep only the longer description.
    found.sort(key=lambda r: (-r.count, r.start_ms))
    kept: list[Repetition] = []
    for repeat in found:
        if all(repeat.end_ms <= k.start_ms or repeat.start_ms >= k.end_ms for k in kept):
            kept.append(repeat)
    return sorted(kept, key=lambda r: r.start_ms)


def _similar(moves: list[Segment]) -> Iterator[Repetition]:
    start = 0
    while start + 3 <= len(moves):
        end = start + 3
        while end <= len(moves) and _are_similar(moves[start:end]):
            end += 1
        end -= 1
        if end - start < 3:
            start += 1
            continue
        group = moves[start:end]
        starts = np.array([move.start_ms for move in group])
        yield Repetition(
            track=group[0].track,
            start_ms=group[0].start_ms,
            end_ms=group[-1].end_ms,
            count=len(group),
            typical_period_ms=float(np.median(np.diff(starts))),
            typical_change=float(np.median([abs(move.change or 0) for move in group])),
        )
        start = end


def _are_similar(moves: list[Segment]) -> bool:
    sizes = np.array([abs(move.change or 0) for move in moves])
    periods = np.diff([move.start_ms for move in moves])
    return all(
        bool((np.abs(v - np.median(v)) <= REPEAT_TOLERANCE * np.median(v)).all())
        for v in (sizes, periods)
    )


def body_phases(tracks: Mapping[str, Sequence[Segment]], timestamps_ms: Array) -> list[Segment]:
    """When anything in the body moves. The starts and ends are candidate onsets and offsets."""
    frames = len(timestamps_ms)
    if not tracks or not frames:
        return []
    moving_tracks, holding_tracks, measured = (np.zeros(frames) for _ in range(3))
    for segments in tracks.values():
        for part in segments:
            where = slice(part.first_index, part.last_index + 1)
            if part.reason is Reason.MISSING:
                continue
            measured[where] += 1
            if part.label is Primitive.HOLD:
                holding_tracks[where] += 1
            elif part.label is not Primitive.UNKNOWN:
                moving_tracks[where] += 1

    seen = measured >= MIN_BODY_COVERAGE * len(tracks)
    # A brief stop between two movements, such as a change of direction, belongs to the movement.
    moving = _bridge(moving_tracks > 0, ~seen, timestamps_ms, MIN_HOLD_MS)
    holding = ~moving & (holding_tracks >= MIN_BODY_COVERAGE * len(tracks))

    parts: list[tuple[int, int, Primitive, Reason | None]] = []
    parts += [(a, b, Primitive.MOVING, None) for a, b in _runs(moving)]
    for a, b in _runs(holding):
        long_enough = timestamps_ms[b] - timestamps_ms[a] >= MIN_HOLD_MS
        parts.append(
            (a, b, Primitive.HOLD, None)
            if long_enough
            else (a, b, Primitive.UNKNOWN, Reason.TOO_SHORT)
        )
    rest = ~moving & ~holding
    parts += [(a, b, Primitive.UNKNOWN, Reason.MISSING) for a, b in _runs(rest & ~seen)]
    parts += [(a, b, Primitive.UNKNOWN, Reason.SLOW_CHANGE) for a, b in _runs(rest & seen)]
    return [
        Segment(
            track="body",
            label=label,
            start_ms=float(timestamps_ms[a]),
            end_ms=float(timestamps_ms[b]),
            first_index=a,
            last_index=b,
            coverage=float(measured[a : b + 1].mean() / len(tracks)),
            reason=reason,
        )
        for a, b, label, reason in sorted(parts, key=lambda part: part[0])
    ]


@dataclass(frozen=True)
class Segmentation:
    tracks: dict[str, list[Segment]]
    repetitions: list[Repetition]
    body: list[Segment]


def segment_motion(features: Mapping[str, FeatureSeries]) -> Segmentation:
    """Segment every usable measurement of one recording.

    Use unsmoothed features. The fitted slope already handles jitter, without adding delay.
    """
    tracks: dict[str, list[Segment]] = {}
    timestamps = np.zeros(0)
    for name, series in features.items():
        track = track_for(series)
        if track is not None:
            tracks[name] = segment_series(series, track)
            timestamps = series.timestamps_ms
    return Segmentation(
        tracks=tracks,
        repetitions=[r for segments in tracks.values() for r in find_repetitions(segments)],
        body=body_phases(tracks, timestamps),
    )
