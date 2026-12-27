"""Angles, directions, distances and speeds.

Angles in 2D are angles in the picture. They equal the real joint angle only when the limb moves in
the plane of the picture, so compare 2D values only between similar camera views.
"""

from dataclasses import replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.preprocessing.normalize import MotionArrays, MotionSpace, body_scale, body_space

# A body part that looks shorter than this, in torso lengths, points almost straight at the camera
# or was misplaced. Its direction would be mostly noise. Not tuned on real clips yet.
MIN_SEGMENT: Final = 0.1

# Speeds are not computed across longer pauses between frames.
MAX_STEP_MS: Final = 100.0

_BODY_SPACES: Final = (MotionSpace.BODY_2D, MotionSpace.BODY_3D)

_RATE: Final = {
    Unit.DEGREES: Unit.DEGREES_PER_SECOND,
    Unit.TORSO_LENGTHS: Unit.TORSO_LENGTHS_PER_SECOND,
}
_SECOND_RATE: Final = {
    Unit.DEGREES: Unit.DEGREES_PER_SECOND_SQUARED,
    Unit.TORSO_LENGTHS: Unit.TORSO_LENGTHS_PER_SECOND_SQUARED,
}


def _series(
    motion: MotionArrays,
    metric: str,
    unit: Unit,
    values: NDArray[np.float64],
    *,
    circular: bool = False,
) -> FeatureSeries:
    return FeatureSeries(
        metric=metric,
        unit=unit,
        space=motion.space,
        frame_ids=motion.frame_ids,
        timestamps_ms=motion.timestamps_ms,
        values=values,
        estimator=motion.estimator,
        circular=circular,
        smoothing=motion.smoothing,
    )


def _segment(motion: MotionArrays, start: str, end: str) -> NDArray[np.float64]:
    """Unit vectors from start to end. NaN if a point is missing or the segment is too short."""
    if motion.space not in _BODY_SPACES:
        raise ValueError("this measurement needs positions in body space")
    vector = motion.of(end) - motion.of(start)
    length = np.linalg.norm(vector, axis=1, keepdims=True)
    unit: NDArray[np.float64] = vector / np.where(length >= MIN_SEGMENT, length, np.nan)
    return unit


# Positions, angles and directions


def joint_angle(
    motion: MotionArrays, metric: str, start: str, joint: str, end: str
) -> FeatureSeries:
    """The angle at `joint`, from 0 (fully folded) to 180 (straight)."""
    first, second = _segment(motion, joint, start), _segment(motion, joint, end)
    # This form stays accurate near 0 and 180, where arccos of the dot product does not.
    angle = 2 * np.arctan2(
        np.linalg.norm(first - second, axis=1), np.linalg.norm(first + second, axis=1)
    )
    return _series(motion, metric, Unit.DEGREES, np.degrees(angle))


def elevation(motion: MotionArrays, metric: str, start: str, end: str) -> FeatureSeries:
    """How far a limb points up: 90 is straight up, 0 level and -90 straight down.

    Up means up in the picture, so this assumes that the camera is level.
    """
    height = np.clip(_segment(motion, start, end)[:, 1], -1, 1)
    return _series(motion, metric, Unit.DEGREES, np.degrees(np.arcsin(height)))


def direction(motion: MotionArrays, metric: str, start: str, end: str) -> FeatureSeries:
    """Direction in the picture: 0 is right, 90 up, 180 left and -90 down. 2D only."""
    if motion.space is not MotionSpace.BODY_2D:
        raise ValueError("direction is defined for 2D body space only")
    segment = _segment(motion, start, end)
    values = np.degrees(np.arctan2(segment[:, 1], segment[:, 0]))
    return _series(motion, metric, Unit.DEGREES, values, circular=True)


def relative_position(
    motion: MotionArrays, metric: str, origin: str, point: str
) -> tuple[FeatureSeries, ...]:
    """Position of one landmark seen from another, as one series per axis."""
    if motion.space not in _BODY_SPACES:
        raise ValueError("this measurement needs positions in body space")
    offset = motion.of(point) - motion.of(origin)
    return tuple(
        _series(motion, f"{metric}_{axis}", Unit.TORSO_LENGTHS, offset[:, index].copy())
        for index, axis in enumerate("xyz"[: offset.shape[1]])
    )


def bilateral_difference(metric: str, left: FeatureSeries, right: FeatureSeries) -> FeatureSeries:
    """Left minus right in each frame. This is a difference, not a fault: many poses are uneven."""
    same = (
        left.unit == right.unit
        and left.space == right.space
        and left.version == right.version
        and left.smoothing == right.smoothing
        and left.estimator == right.estimator
        and np.array_equal(left.frame_ids, right.frame_ids)
        and np.array_equal(left.timestamps_ms, right.timestamps_ms)
    )
    if not same:
        raise ValueError("left and right must come from the same recording and use the same unit")
    if left.circular or right.circular:
        raise ValueError("directions are mirror images on the two sides; compare elevations")
    return replace(left, metric=metric, values=left.values - right.values)


def hip_displacement(camera: MotionArrays) -> tuple[FeatureSeries, FeatureSeries]:
    """Movement of the mid-hips across and up the picture since the first frame that shows them.

    An indication of travel and jumps, not a distance in the room: moving toward the camera is
    invisible, and a moving camera looks like a moving dancer.
    """
    if camera.space is not MotionSpace.CAMERA_2D:
        raise ValueError("displacement needs camera space, because body space removes travel")
    scale = body_scale(camera)
    hips = (camera.of("left_hip") + camera.of("right_hip")) / 2
    known = np.flatnonzero(np.isfinite(hips).all(axis=1))
    start = hips[known[0]] if known.size else np.nan
    moved = (hips - start) / (np.nan if scale is None else scale)
    return (
        _series(camera, "hip_displacement_x", Unit.TORSO_LENGTHS, moved[:, 0].copy()),
        _series(camera, "hip_displacement_y", Unit.TORSO_LENGTHS, moved[:, 1].copy()),
    )


def shoulder_span(motion: MotionArrays) -> FeatureSeries:
    """How far the left shoulder is to the right of the right shoulder in the picture.

    Largest when the dancer faces the camera, near zero side-on, and negative from behind. A turn
    makes it swing, but it cannot tell which way the dancer turns. It relies on the model naming
    left and right correctly from behind.
    """
    if motion.space not in _BODY_SPACES:
        raise ValueError("this measurement needs positions in body space")
    span = motion.of("left_shoulder")[:, 0] - motion.of("right_shoulder")[:, 0]
    return _series(motion, "shoulder_span", Unit.TORSO_LENGTHS, span)


# Speeds


def _slopes(
    values: NDArray[np.float64], seconds: NDArray[np.float64], circular: bool, max_step_ms: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    steps = np.diff(seconds)
    changes = np.diff(values)
    if circular:
        changes = (changes + 180) % 360 - 180
    allowed = steps <= max_step_ms / 1000
    return np.where(allowed, changes / steps, np.nan), steps


def velocity(series: FeatureSeries, max_step_ms: float = MAX_STEP_MS) -> FeatureSeries:
    """Rate of change per second at each frame, from the frames before and after it.

    Uses the real time between frames. The value is missing at both ends, next to missing values and
    across long pauses. It looks one frame ahead, so it is not for live use.
    """
    return _derivative(series, max_step_ms, order=1)


def acceleration(series: FeatureSeries, max_step_ms: float = MAX_STEP_MS) -> FeatureSeries:
    """Change of velocity per second. Very sensitive to jitter, so smooth the input first."""
    return _derivative(series, max_step_ms, order=2)


def _derivative(series: FeatureSeries, max_step_ms: float, order: int) -> FeatureSeries:
    units = _RATE if order == 1 else _SECOND_RATE
    if series.unit not in units:
        raise ValueError(f"{series.metric} is already a rate of change")
    values = np.full(series.values.shape, np.nan)
    if values.size >= 3:
        slopes, steps = _slopes(
            series.values, series.timestamps_ms / 1000, series.circular, max_step_ms
        )
        before, after = slopes[:-1], slopes[1:]
        step_before, step_after = steps[:-1], steps[1:]
        span = step_before + step_after
        # Weighted so that uneven frame timing gives the exact result for steady acceleration.
        values[1:-1] = (
            (before * step_after + after * step_before) / span
            if order == 1
            else 2 * (after - before) / span
        )
        # The middle value must exist too, even where it cancels out.
        values[~series.valid] = np.nan
    name = "velocity" if order == 1 else "acceleration"
    return replace(
        series,
        metric=f"{series.metric}_{name}",
        unit=units[series.unit],
        values=values,
        circular=False,
    )


def landmark_speed(
    motion: MotionArrays, landmark: str, max_step_ms: float = MAX_STEP_MS
) -> FeatureSeries:
    """How fast a landmark moves relative to the hips, in any direction."""
    if motion.space not in _BODY_SPACES:
        raise ValueError("this measurement needs positions in body space")
    axes = [
        velocity(
            _series(motion, landmark, Unit.TORSO_LENGTHS, motion.of(landmark)[:, axis].copy()),
            max_step_ms,
        ).values
        for axis in range(motion.positions.shape[2])
    ]
    speed = np.sqrt(np.sum(np.square(axes), axis=0))
    return _series(motion, f"{landmark}_speed", Unit.TORSO_LENGTHS_PER_SECOND, speed)


# The standard set

_ANGLES: Final = {
    "elbow": ("shoulder", "elbow", "wrist"),
    "shoulder": ("hip", "shoulder", "elbow"),
    "hip": ("shoulder", "hip", "knee"),
    "knee": ("hip", "knee", "ankle"),
}
_LIMBS: Final = {
    "upper_arm": ("shoulder", "elbow"),
    "forearm": ("elbow", "wrist"),
    "thigh": ("hip", "knee"),
    "shin": ("knee", "ankle"),
    "leg": ("hip", "ankle"),
}
# The models mark different points on the foot, so the metric name says which one was used.
_TOES: Final = ("foot_index", "big_toe")


def general_features(camera: MotionArrays) -> dict[str, FeatureSeries]:
    """Measurements that apply to any movement, whether or not its name is known."""
    body = body_space(camera)
    features: list[FeatureSeries] = [*hip_displacement(camera), shoulder_span(body)]
    for side in ("left", "right"):
        for name, points in _ANGLES.items():
            start, joint, end = (f"{side}_{point}" for point in points)
            features.append(joint_angle(body, f"{side}_{name}_angle", start, joint, end))
        for toe in _TOES:
            if f"{side}_{toe}" in body.names:
                metric = f"{side}_ankle_angle_to_{toe}"
                points = (f"{side}_knee", f"{side}_ankle", f"{side}_{toe}")
                features.append(joint_angle(body, metric, *points))
        for name, (near, far) in _LIMBS.items():
            start, end = f"{side}_{near}", f"{side}_{far}"
            features.append(elevation(body, f"{side}_{name}_elevation", start, end))
            features.append(direction(body, f"{side}_{name}_direction", start, end))
        for part in ("wrist", "ankle"):
            point = f"{side}_{part}"
            features.extend(relative_position(body, f"{point}_from_hip", f"{side}_hip", point))
            features.append(landmark_speed(body, point))

    by_name = {feature.metric: feature for feature in features}
    paired = [name for name in by_name if name.startswith("left_")]
    for left in paired:
        if left.endswith(("_elevation", "_angle")) or "_angle_to_" in left:
            name = left.removeprefix("left_")
            features.append(
                bilateral_difference(
                    f"{name}_left_minus_right", by_name[left], by_name[f"right_{name}"]
                )
            )
    features.extend(
        velocity(feature)
        for feature in tuple(features)
        if feature.unit is Unit.DEGREES and not feature.metric.endswith("_left_minus_right")
    )
    return {feature.metric: feature for feature in features}
