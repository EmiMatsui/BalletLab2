"""Summarize any recording, whether or not its movement has a name.

A number is given only when enough of the interval was measured. Otherwise it is None, with the
reason. Missing frames are never filled in.
"""

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.contracts.metrics import (
    Evidence,
    Issue,
    MetricResult,
    MotionSummary,
    RecordingQuality,
    Reliability,
    Statistic,
)
from motion_engine.contracts.pose import PoseSequence
from motion_engine.contracts.segments import Primitive, Segment
from motion_engine.features.kinematics import general_features
from motion_engine.preprocessing.normalize import camera_space
from motion_engine.segmentation.primitives import (
    MAX_GAP_MS,
    SLOPE_WINDOW_MS,
    Segmentation,
    segment_motion,
    windowed_slope,
)

Array = NDArray[np.float64]

# Starting values, not tuned on real dance clips.
MIN_COVERAGE: Final = 0.5
FULL_COVERAGE: Final = 0.9
MIN_VALUES: Final = 3

# RTMW put the toes in the wrong place on a test photo. See decision 0009.
_UNVERIFIED: Final = ("_angle_to_big_toe",)

_RATES: Final = {
    Unit.DEGREES: Unit.DEGREES_PER_SECOND,
    Unit.TORSO_LENGTHS: Unit.TORSO_LENGTHS_PER_SECOND,
}
WHOLE_RECORDING: Final = (
    Statistic.MINIMUM,
    Statistic.MAXIMUM,
    Statistic.RANGE,
    Statistic.MEDIAN,
    Statistic.FASTEST,
)


def can_summarize(series: FeatureSeries) -> bool:
    """Directions wrap around, so they have no lowest or highest value. Rates have `fastest`."""
    return series.unit in _RATES and not series.circular


def _steady_values(times: Array, values: Array) -> Array:
    """The middle one of each three neighboring values, so one misplaced frame is not a peak.

    NaN where the neighbors are missing or too far away in time.
    """
    result = np.full(values.shape, np.nan)
    if values.size >= 3:
        # np.median gives NaN if any of the three is missing.
        middle = np.median(np.stack([values[:-2], values[1:-1], values[2:]]), axis=0)
        near = times[2:] - times[:-2] <= 2 * MAX_GAP_MS
        result[1:-1] = np.where(near, middle, np.nan)
    return result


def _longest_gap_ms(times: Array, valid: NDArray[np.bool_]) -> float:
    """Longest time between measured values, counting the edges of the interval."""
    return float(np.diff(np.concatenate([times[:1], times[valid], times[-1:]])).max())


def _compute(statistic: Statistic, times: Array, values: Array) -> tuple[float, float | None]:
    """The value and its moment. NaN if it cannot be computed."""
    measured = values[np.isfinite(values)]
    if statistic is Statistic.MEDIAN:
        return float(np.median(measured)), None
    if statistic is Statistic.SPREAD:
        low, high = np.percentile(measured, [5, 95])
        return float(high - low), None
    if statistic is Statistic.CHANGE:
        return float(measured[-1] - measured[0]), None

    if statistic is Statistic.FASTEST:
        curve = windowed_slope(times, values, SLOPE_WINDOW_MS)
        ranked = np.abs(curve)
    else:
        curve = _steady_values(times, values)
        ranked = -curve if statistic is Statistic.MINIMUM else curve
    if not np.isfinite(curve).any():
        return np.nan, None
    if statistic is Statistic.RANGE:
        return float(np.nanmax(curve) - np.nanmin(curve)), None
    index = int(np.nanargmax(ranked))
    return float(curve[index]), float(times[index])


def summarize(
    series: FeatureSeries, statistic: Statistic, first: int = 0, last: int | None = None
) -> MetricResult:
    """One number for the frames from index `first` to `last`, both included."""
    if not can_summarize(series):
        raise ValueError(f"{series.metric} cannot be summarized")
    if not series.values.size:
        raise ValueError(f"{series.metric} has no frames")
    stop = series.values.size if last is None else last + 1
    if not 0 <= first < stop <= series.values.size:
        raise ValueError("the interval is outside the recording")
    times, values = series.timestamps_ms[first:stop], series.values[first:stop]
    valid = np.isfinite(values)
    coverage = float(valid.mean())

    value: float | None = None
    at_ms: float | None = None
    issues: list[Issue] = []
    if not valid.any():
        issues.append(Issue.NOT_MEASURED)
    elif coverage < MIN_COVERAGE:
        issues.append(Issue.LOW_COVERAGE)
    elif valid.sum() < MIN_VALUES:
        issues.append(Issue.TOO_SHORT)
    else:
        number, at_ms = _compute(statistic, times, values)
        if np.isfinite(number):
            value = number
        else:
            # Values exist, but never enough of them next to each other.
            issues.append(Issue.LOW_COVERAGE)

    if value is not None:
        if coverage < FULL_COVERAGE or _longest_gap_ms(times, valid) > MAX_GAP_MS:
            issues.append(Issue.PARTLY_MISSING)
        if any(name in series.metric for name in _UNVERIFIED):
            issues.append(Issue.UNVERIFIED_POINTS)
        reliability = Reliability.LIMITED if issues else Reliability.USABLE
    else:
        reliability = Reliability.UNAVAILABLE

    return MetricResult(
        metric=series.metric,
        statistic=statistic,
        value=value,
        unit=_RATES[series.unit] if statistic is Statistic.FASTEST else series.unit,
        space=series.space,
        coverage=coverage,
        reliability=reliability,
        issues=tuple(issues),
        start_ms=float(times[0]),
        end_ms=float(times[-1]),
        at_ms=at_ms,
        estimator=series.estimator,
        smoothing=series.smoothing,
        feature_version=series.version,
    )


def _evidence(features: dict[str, FeatureSeries], segmentation: Segmentation) -> list[Evidence]:
    segments: Sequence[Segment] = sorted(
        (
            segment
            for parts in segmentation.tracks.values()
            for segment in parts
            if segment.label is not Primitive.UNKNOWN
        ),
        key=lambda segment: (segment.start_ms, segment.track),
    )
    found = []
    for number, segment in enumerate(segments, start=1):
        wanted = (
            (Statistic.MEDIAN, Statistic.SPREAD)
            if segment.label is Primitive.HOLD
            else (Statistic.CHANGE, Statistic.FASTEST)
        )
        series = features[segment.track]
        results = tuple(
            summarize(series, statistic, segment.first_index, segment.last_index)
            for statistic in wanted
        )
        found.append(Evidence(id=f"E{number}", segment=segment, results=results))
    return found


def recording_quality(sequence: PoseSequence) -> RecordingQuality:
    if not sequence.frames:
        raise ValueError("the sequence has no frames")
    times = np.array([frame.timestamp_ms for frame in sequence.frames])
    seen = np.array([frame.person_detected for frame in sequence.frames])
    duration = float(times[-1] - times[0])
    return RecordingQuality(
        frames=len(times),
        duration_ms=duration,
        frames_per_second=(len(times) - 1) * 1000 / duration if duration else None,
        person_coverage=float(seen.mean()),
        longest_without_person_ms=0.0 if seen.all() else _longest_gap_ms(times, seen),
    )


def summarize_motion(sequence: PoseSequence) -> MotionSummary:
    """Everything that can be said about a recording without knowing what movement it shows."""
    quality = recording_quality(sequence)
    features = general_features(camera_space(sequence))
    segmentation = segment_motion(features)
    return MotionSummary(
        quality=quality,
        features=features,
        metrics={
            name: {statistic: summarize(series, statistic) for statistic in WHOLE_RECORDING}
            for name, series in features.items()
            if can_summarize(series)
        },
        tracks=segmentation.tracks,
        body=segmentation.body,
        evidence=_evidence(features, segmentation),
        repetitions=segmentation.repetitions,
    )
