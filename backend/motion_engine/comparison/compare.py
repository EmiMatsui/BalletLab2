"""Compare two recordings of any movement, if a fair comparison is possible.

Nothing here knows which movement it is, and nothing decides which performance is better.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.alignment.dtw import AlignmentSettings, Failure, Performance, align
from motion_engine.contracts.comparison import (
    Caution,
    Comparison,
    ComparisonResult,
    Interval,
    MeasurementDifference,
    PhaseMatch,
    PhasePair,
    Refusal,
    Timing,
)
from motion_engine.contracts.features import FeatureSeries
from motion_engine.contracts.pose import EstimatorMetadata, PoseSequence
from motion_engine.contracts.segments import Primitive, Segment
from motion_engine.features.kinematics import general_features
from motion_engine.media import View
from motion_engine.preprocessing.normalize import camera_space
from motion_engine.segmentation.primitives import Segmentation, segment_motion

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]

# All in degrees, so they need no scaling. Ankles are left out because the toe points of RTMW are
# uncertain, and shoulder width because it has another unit.
MEASUREMENTS: Final = tuple(
    f"{side}_{part}"
    for part in (
        "knee_angle",
        "hip_angle",
        "leg_elevation",
        "elbow_angle",
        "shoulder_angle",
        "upper_arm_elevation",
    )
    for side in ("left", "right")
)
_TRAVEL: Final = ("hip_displacement_x", "hip_displacement_y")

# Starting values, not tuned on real dance clips.
MIN_COVERAGE: Final = 0.5
"""A measurement must have a value in this share of the frames of both recordings."""
MIN_MEASUREMENTS: Final = 6
MIN_USED_FRAMES: Final = 0.7
FULL_COVERAGE: Final = 0.9
MARGIN_MS: Final = 200.0
"""Kept before and after the movement, because its start and end are not exact."""
SMALL_RANGE: Final = 30.0
"""Degrees. An angle that varies less is not enlarged, so jitter does not look like movement."""
AT_LIMIT: Final = 0.9
"""Close to the edge of the window, as a share of the window."""
MAX_AT_LIMIT: Final = 0.05


@dataclass(frozen=True)
class Recording:
    sequence: PoseSequence
    view: View
    camera_moving: bool | None = None


@dataclass(frozen=True, eq=False)
class _Side:
    """One recording, measured, and the part of it that is compared."""

    times: Array
    features: Mapping[str, FeatureSeries]
    segmentation: Segmentation
    first: int
    last: int

    @property
    def interval(self) -> Interval:
        return Interval(float(self.times[self.first]), float(self.times[self.last]))

    def values(self, metric: str) -> Array:
        return self.features[metric].values[self.first : self.last + 1]

    def coverage(self, metric: str) -> float:
        return float(np.isfinite(self.values(metric)).mean())


def _same_model(a: EstimatorMetadata, b: EstimatorMetadata) -> bool:
    """The hardware may differ, because it runs the same model."""
    return (a.name, a.version, a.model, a.convention) == (b.name, b.version, b.model, b.convention)


def _incompatibilities(reference: Recording, attempt: Recording) -> tuple[Refusal, ...]:
    found = []
    models = [recording.sequence.frames[0].estimator for recording in (reference, attempt)]
    if not _same_model(*models):
        found.append(Refusal.DIFFERENT_POSE_MODEL)
    if {reference.view, attempt.view} & {View.UNKNOWN, View.CHANGING}:
        found.append(Refusal.VIEW_NOT_COMPARABLE)
    elif reference.view is not attempt.view:
        found.append(Refusal.DIFFERENT_VIEW)
    return tuple(found)


def _measure(recording: Recording, tracks: Sequence[str]) -> _Side:
    features = general_features(camera_space(recording.sequence))
    segmentation = segment_motion({name: features[name] for name in tracks})
    times = next(iter(features.values())).timestamps_ms
    return _Side(times, features, segmentation, 0, len(times) - 1)


def _trimmed(side: _Side) -> _Side:
    """From just before the first movement to just after the last one."""
    moving = [part for part in side.segmentation.body if part.label is Primitive.MOVING]
    start, end = moving[0].start_ms - MARGIN_MS, moving[-1].end_ms + MARGIN_MS
    first = int(np.searchsorted(side.times, start))
    last = int(np.searchsorted(side.times, end, side="right")) - 1
    return _Side(side.times, side.features, side.segmentation, first, last)


def _moves(side: _Side) -> bool:
    return any(part.label is Primitive.MOVING for part in side.segmentation.body)


def _refused(*reasons: Refusal) -> Comparison:
    return Comparison(refusals=reasons, result=None)


def compare(
    reference: Recording,
    attempt: Recording,
    settings: AlignmentSettings | None = None,
    *,
    trim: bool = True,
) -> Comparison:
    """`trim` leaves out stillness before and after the movement, if both have movement."""
    settings = settings or AlignmentSettings()
    if not reference.sequence.frames or not attempt.sequence.frames:
        return _refused(Refusal.NOT_ENOUGH_VISIBLE)
    if refusals := _incompatibilities(reference, attempt):
        return _refused(*refusals)

    # A moving camera looks like a moving dancer, so travel is then not used.
    travel = () if reference.camera_moving or attempt.camera_moving else _TRAVEL
    tracks = (*MEASUREMENTS, "shoulder_span", *travel)
    a, b = _measure(reference, tracks), _measure(attempt, tracks)
    if trim and _moves(a) and _moves(b):
        a, b = _trimmed(a), _trimmed(b)

    used = [m for m in MEASUREMENTS if min(a.coverage(m), b.coverage(m)) >= MIN_COVERAGE]
    if len(used) < MIN_MEASUREMENTS:
        return _refused(Refusal.NOT_ENOUGH_VISIBLE)
    aligned = align(_performance(a, used), _performance(b, used), settings)
    if aligned.failure is Failure.TOO_LARGE:
        return _refused(Refusal.TOO_LONG)
    if (
        aligned.failure is Failure.NOT_ENOUGH_DATA
        or min(aligned.used_a, aligned.used_b) < MIN_USED_FRAMES
    ):
        return _refused(Refusal.NOT_ENOUGH_VISIBLE)
    if aligned.path is None:
        return _refused(Refusal.NO_MATCH_IN_TIME)

    # From here on, frame numbers count from the start of the original recordings.
    path = aligned.path + [a.first, b.first]
    matched = np.column_stack([a.times[path[:, 0]], b.times[path[:, 1]]])
    differences = tuple(
        _difference(metric, a, b, path, matched, metric in used) for metric in MEASUREMENTS
    )
    offset = _offset_ms(a, b, matched)

    moving_a, moving_b = _moving_frames(a)[path[:, 0]], _moving_frames(b)[path[:, 1]]

    cautions = []
    either = moving_a | moving_b
    if settings.window is not None and either.any():
        parts = [
            (matched[:, n] - side.interval.start_ms) / max(side.interval.duration_ms, 1e-9)
            for n, side in enumerate((a, b))
        ]
        apart = np.abs(parts[1] - parts[0])[either]
        if (apart >= AT_LIMIT * settings.window).mean() > MAX_AT_LIMIT:
            cautions.append(Caution.TIMING_AT_LIMIT)
    lowest = min(min(a.coverage(m), b.coverage(m)) for m in MEASUREMENTS)
    if min(aligned.used_a, aligned.used_b, lowest) < FULL_COVERAGE:
        cautions.append(Caution.PARTLY_HIDDEN)

    return Comparison(
        refusals=(),
        result=ComparisonResult(
            reference=a.interval,
            attempt=b.interval,
            distance=_distance(a, b, path, used),
            differences=differences,
            timing=_timing(a, b, matched, offset, np.flatnonzero(moving_a & moving_b)),
            phases=_all_phases(a, b, path),
            matched_ms=matched,
            cautions=tuple(cautions),
        ),
    )


def _pattern(values: Array) -> Array:
    """The course of a movement without its size, used only to match moments.

    Matching on the angles themselves goes wrong when one leg is lower: its hold is then matched
    with the instant at which the other leg passes the same height.
    """
    low, high = np.nanpercentile(values, [5, 95])
    result: Array = (values - (low + high) / 2) / max(high - low, SMALL_RANGE)
    return result


def _performance(side: _Side, metrics: Sequence[str]) -> Performance:
    values = np.column_stack([_pattern(side.values(metric)) for metric in metrics])
    return Performance(values, side.times[side.first : side.last + 1])


def _distance(a: _Side, b: _Side, path: NDArray[np.int64], metrics: Sequence[str]) -> float:
    """Root mean square difference of each pair of moments, averaged over the pairs."""
    apart = np.column_stack(
        [
            b.features[metric].values[path[:, 1]] - a.features[metric].values[path[:, 0]]
            for metric in metrics
        ]
    )
    return float(np.sqrt(np.nanmean(apart**2, axis=1)).mean())


def _difference(
    metric: str, a: _Side, b: _Side, path: NDArray[np.int64], matched: Array, used: bool
) -> MeasurementDifference:
    typical = largest = reference_ms = attempt_ms = None
    if used:
        apart = b.features[metric].values[path[:, 1]] - a.features[metric].values[path[:, 0]]
        measured = apart[np.isfinite(apart)]
        if measured.size >= 3:
            typical = float(np.median(np.abs(measured)))
            # The middle one of three neighbors, so one misplaced frame is not the largest.
            steady = np.median(np.stack([apart[:-2], apart[1:-1], apart[2:]]), axis=0)
            if np.isfinite(steady).any():
                index = int(np.nanargmax(np.abs(steady)))
                largest = float(steady[index])
                reference_ms, attempt_ms = (float(ms) for ms in matched[index + 1])
    return MeasurementDifference(
        metric=metric,
        typical=typical,
        largest=largest,
        largest_reference_ms=reference_ms,
        largest_attempt_ms=attempt_ms,
        reference_coverage=a.coverage(metric),
        attempt_coverage=b.coverage(metric),
    )


# Timing


def _offset_ms(a: _Side, b: _Side, matched: Array) -> Array:
    """How much later the attempt is than if its speed differed evenly. In time of the attempt."""
    expected = (matched[:, 0] - _movement(a).start_ms) * _duration_ratio(a, b)
    offset: Array = matched[:, 1] - _movement(b).start_ms - expected
    return offset


def _moving_frames(side: _Side) -> Mask:
    """Where a matched angle moves. Only there can the match tell one moment from the next.

    Travel and turning do not count: the match does not look at them.
    """
    moving = np.zeros(side.times.shape, dtype=bool)
    for metric in MEASUREMENTS:
        for part in side.segmentation.tracks[metric]:
            if part.label not in (Primitive.HOLD, Primitive.UNKNOWN):
                moving[part.first_index : part.last_index + 1] = True
    return moving


def _movement(side: _Side) -> Interval:
    """From the first to the last movement, without the margins."""
    inside = [
        part
        for part in side.segmentation.body
        if part.label is Primitive.MOVING
        and part.last_index >= side.first
        and part.first_index <= side.last
    ]
    return Interval(inside[0].start_ms, inside[-1].end_ms) if inside else side.interval


def _duration_ratio(a: _Side, b: _Side) -> float:
    return _movement(b).duration_ms / max(_movement(a).duration_ms, 1e-9)


def _timing(a: _Side, b: _Side, matched: Array, offset: Array, moving: NDArray[np.int64]) -> Timing:
    typical = largest = reference_ms = attempt_ms = None
    if moving.size:
        index = int(moving[np.argmax(np.abs(offset[moving]))])
        typical = float(np.median(np.abs(offset[moving])))
        largest = float(offset[index])
        reference_ms, attempt_ms = (float(ms) for ms in matched[index])
    return Timing(
        duration_ratio=_duration_ratio(a, b),
        typical_offset_ms=typical,
        largest_offset_ms=largest,
        largest_reference_ms=reference_ms,
        largest_attempt_ms=attempt_ms,
    )


# Parts


def _all_phases(a: _Side, b: _Side, path: NDArray[np.int64]) -> tuple[PhasePair, ...]:
    tracks = {"body": (a.segmentation.body, b.segmentation.body)}
    for name, parts in a.segmentation.tracks.items():
        tracks[name] = (parts, b.segmentation.tracks[name])
    return tuple(
        pair
        for name, (first, second) in tracks.items()
        for pair in match_phases(name, _complete(first, a), _complete(second, b), path)
    )


def _complete(parts: Sequence[Segment], side: _Side) -> list[Segment]:
    """Known parts with a real start and end, inside what was compared."""
    return [
        part
        for part in parts
        if part.label is not Primitive.UNKNOWN
        and part.first_index >= max(side.first, 1)
        and part.last_index <= min(side.last, len(side.times) - 2)
    ]


def match_phases(
    track: str,
    reference: Sequence[Segment],
    attempt: Sequence[Segment],
    path: NDArray[np.int64],
) -> list[PhasePair]:
    """Pair parts that do the same thing at matched moments.

    The path only decides which parts belong together. Their times come from each recording.
    """
    part_at: list[dict[int, int]] = []
    for parts in (reference, attempt):
        part_at.append(
            {f: n for n, p in enumerate(parts) for f in range(p.first_index, p.last_index + 1)}
        )
    together: defaultdict[tuple[int, int], int] = defaultdict(int)
    size_a: defaultdict[int, int] = defaultdict(int)
    size_b: defaultdict[int, int] = defaultdict(int)
    for frame_a, frame_b in path.tolist():
        x, y = part_at[0].get(frame_a), part_at[1].get(frame_b)
        if x is not None:
            size_a[x] += 1
        if y is not None:
            size_b[y] += 1
        if x is not None and y is not None and _alike(reference[x], attempt[y]):
            together[x, y] += 1

    inside_a: defaultdict[int, list[int]] = defaultdict(list)
    """Parts of the attempt that lie mostly in one part of the reference, and the reverse."""
    inside_b: defaultdict[int, list[int]] = defaultdict(list)
    for (x, y), count in together.items():
        if count > size_b[y] / 2:
            inside_a[x].append(y)
        if count > size_a[x] / 2:
            inside_b[y].append(x)

    pairs, explained = [], set()
    for x, part in enumerate(reference):
        whole = Interval(part.start_ms, part.end_ms)
        partner: Interval | None = None
        others = inside_a[x]
        owner = next((y for y, members in inside_b.items() if x in members), None)
        if owner is not None and len(inside_b[owner]) > 1:
            match, others = PhaseMatch.MERGED, [owner]
        elif len(others) > 1:
            match = PhaseMatch.SPLIT
        elif len(others) == 1 and owner == others[0]:
            match = PhaseMatch.MATCHED
        else:
            match, others = PhaseMatch.ONLY_IN_REFERENCE, []
        if others:
            explained.update(others)
            partner = Interval(
                min(attempt[y].start_ms for y in others), max(attempt[y].end_ms for y in others)
            )
        pairs.append(PhasePair(track, part.label, match, whole, partner))
    pairs += [
        PhasePair(
            track,
            part.label,
            PhaseMatch.ONLY_IN_ATTEMPT,
            None,
            Interval(part.start_ms, part.end_ms),
        )
        for y, part in enumerate(attempt)
        if y not in explained
    ]
    return pairs


def _alike(a: Segment, b: Segment) -> bool:
    """The same kind of movement in the same direction."""
    same_way = a.change is None or b.change is None or (a.change > 0) == (b.change > 0)
    return a.label is b.label and (a.label is Primitive.HOLD or same_way)
