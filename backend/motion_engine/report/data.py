"""Turn a motion summary into the data that the report page shows. No judgments are added."""

from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.contracts.metrics import Issue, MetricResult, MotionSummary, Statistic
from motion_engine.contracts.segments import Primitive, Reason, Segment

Json = dict[str, Any]

# Left and right are drawn together. A pair is left out if the pose model has no such points.
_PAIRS: Final = (
    ("knee_angle", "Knee angle", "180° is straight"),
    ("hip_angle", "Hip angle", "Between the trunk and the thigh"),
    ("leg_elevation", "Leg height", "−90° hangs down, 0° is level"),
    ("ankle_angle_to_foot_index", "Ankle angle", "Between the shin and the toes"),
    (
        "ankle_angle_to_big_toe",
        "Ankle angle",
        "Between the shin and the toes. Toe position uncertain",
    ),
    ("elbow_angle", "Elbow angle", "180° is straight"),
    ("shoulder_angle", "Shoulder angle", "Between the trunk and the upper arm"),
    ("upper_arm_elevation", "Upper arm height", "−90° hangs down, 0° is level"),
)
_SINGLES: Final = (
    ("hip_displacement_x", "Travel across", "Hips, right is positive"),
    ("hip_displacement_y", "Travel up and down", "Hips, up is positive"),
    ("shoulder_span", "Shoulder width", "Negative when seen from behind"),
)
_UNITS: Final = {
    Unit.DEGREES: "°",
    Unit.DEGREES_PER_SECOND: "°/s",
    Unit.TORSO_LENGTHS: " torso",
    Unit.TORSO_LENGTHS_PER_SECOND: " torso/s",
}
ISSUES: Final = {
    Issue.NOT_MEASURED: "Never visible",
    Issue.LOW_COVERAGE: "Seen too rarely",
    Issue.TOO_SHORT: "Too few frames",
    Issue.PARTLY_MISSING: "Partly hidden",
    Issue.UNVERIFIED_POINTS: "Toe position uncertain",
}
_REASONS: Final = {
    Reason.MISSING: "Not visible",
    Reason.TOO_SHORT: "Too brief to call still",
    Reason.SLOW_CHANGE: "Slow change",
}


def _state(label: Primitive) -> str:
    if label is Primitive.HOLD:
        return "still"
    return "unknown" if label is Primitive.UNKNOWN else "moving"


def _movement(segment: Segment, name: str) -> str:
    """What happened in the picture, in plain words."""
    increase = (segment.change or 0) > 0
    match segment.label:
        case Primitive.HOLD:
            return f"{name} stays still"
        case Primitive.FLEXION:
            return f"{name} gets smaller"
        case Primitive.EXTENSION:
            return f"{name} gets larger"
        case Primitive.RAISING:
            return f"{name} rises"
        case Primitive.LOWERING:
            return f"{name} lowers"
        case Primitive.TURNING:
            return f"Shoulders {'widen' if increase else 'narrow'}, possibly a turn"
        case Primitive.TRANSLATION if segment.track.endswith("_y"):
            return f"Hips move {'up' if increase else 'down'}"
        case Primitive.TRANSLATION:
            return f"Hips move {'right' if increase else 'left'}"
        case Primitive.MOVING:
            return "Something moves"
        case Primitive.UNKNOWN:
            return _REASONS[segment.reason or Reason.MISSING]


def _number(value: float | None, unit: Unit) -> float | None:
    if value is None:
        return None
    # Adding zero turns -0.0 into 0.0.
    return round(value, 2 if unit is Unit.TORSO_LENGTHS else 1) + 0.0


def _result(result: MetricResult) -> Json:
    degrees = result.unit in (Unit.DEGREES, Unit.DEGREES_PER_SECOND)
    return {
        "value": None if result.value is None else round(result.value, 0 if degrees else 2) + 0.0,
        "unit": _UNITS[result.unit],
        "at": result.at_ms,
        "coverage": round(result.coverage, 3),
        "reliability": result.reliability.value,
        "issues": [ISSUES[issue] for issue in result.issues],
    }


def _parts(segments: Sequence[Segment], name: str) -> list[Json]:
    return [
        {
            "start": segment.start_ms,
            "end": segment.end_ms,
            "state": _state(segment.label),
            "text": _movement(segment, name),
        }
        for segment in segments
    ]


def _limit(results: dict[Statistic, MetricResult]) -> str | None:
    """A warning that applies to the whole measurement. Missing parts are visible in the chart."""
    unverified = any(Issue.UNVERIFIED_POINTS in result.issues for result in results.values())
    return ISSUES[Issue.UNVERIFIED_POINTS] if unverified else None


def _line(series: FeatureSeries, name: str) -> Json:
    return {"name": name, "values": [_number(v, series.unit) for v in _optional(series)]}


def _optional(series: FeatureSeries) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in series.values]


def _names() -> dict[str, str]:
    names = {metric: title for metric, title, _ in _SINGLES}
    for metric, title, _ in _PAIRS:
        for side in ("left", "right"):
            names[f"{side}_{metric}"] = f"{side.capitalize()} {title.lower()}"
        names[f"{metric}_left_minus_right"] = f"{title}, left minus right"
    return names


def report_data(summary: MotionSummary, *, title: str, notes: Sequence[str] = ()) -> Json:
    """Everything on the page, as plain JSON values. Missing values stay null."""
    names = _names()
    features, quality = summary.features, summary.quality
    first = next(iter(features.values()))

    charts = []
    for metric, heading, note in _PAIRS:
        if f"left_{metric}" in features:
            left, right = features[f"left_{metric}"], features[f"right_{metric}"]
            lines = [_line(left, "Left"), _line(right, "Right")]
            charts.append({"title": heading, "note": note, "unit": "°", "lines": lines})
    for metric, heading, note in _SINGLES:
        lines = [_line(features[metric], heading)]
        unit = _UNITS[features[metric].unit]
        charts.append({"title": heading, "note": note, "unit": unit, "lines": lines})

    rows: list[Json] = [{"name": "Whole body", "parts": _parts(summary.body, "Whole body")}]
    rows += [
        {
            "name": names[metric],
            "parts": _parts(summary.tracks[metric], names[metric]),
            "limit": _limit(summary.metrics[metric]),
        }
        for metric in names
        if metric in summary.tracks
    ]
    return {
        "title": title,
        "notes": list(notes),
        "model": f"{first.estimator.name} {first.estimator.version}, {first.estimator.model}",
        "quality": {
            "duration": quality.duration_ms,
            "frames": quality.frames,
            "fps": quality.frames_per_second,
            "person": quality.person_coverage,
            "gap": quality.longest_without_person_ms,
        },
        "times": [round(float(t), 1) for t in first.timestamps_ms],
        "rows": rows,
        "charts": charts,
        "metrics": [
            {
                "name": names[metric],
                "results": {s.value: _result(r) for s, r in summary.metrics[metric].items()},
            }
            for metric in names
            if metric in summary.metrics
        ],
        "events": [
            {
                "id": item.id,
                "start": item.segment.start_ms,
                "end": item.segment.end_ms,
                "state": _state(item.segment.label),
                "text": _movement(item.segment, names[item.segment.track]),
                "results": {r.statistic.value: _result(r) for r in item.results},
            }
            for item in summary.evidence
        ],
        "repetitions": [
            {
                "name": names[repeat.track],
                "start": repeat.start_ms,
                "end": repeat.end_ms,
                "count": repeat.count,
                "period": repeat.typical_period_ms,
            }
            for repeat in summary.repetitions
        ],
    }
