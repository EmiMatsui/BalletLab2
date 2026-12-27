"""Turn a pose sequence into arrays that can be compared between recordings.

Two kinds of space are kept apart:

- Camera space keeps where the dancer is in the picture, so it can show travel.
- Body space is measured from the middle of the hips in torso lengths. It removes the dancer's
  place, size and distance from the camera.

In every space x points to the right of the picture and y points up. In 3D, z points toward the
camera. Body space keeps these directions: it does not turn with the dancer, so facing another way
still changes the values.

Missing landmarks are NaN and marked invalid. They are never filled in.
"""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.landmarks import LANDMARK_NAMES, mirror_name
from motion_engine.contracts.pose import CoordinateSpace, EstimatorMetadata, PoseSequence

NORMALIZATION_VERSION: Final = "1"

# A torso shorter than this, in image heights or meters, is treated as a failed measurement.
MIN_TORSO_LENGTH: Final = 1e-3

_HIPS: Final = ("left_hip", "right_hip")
_SHOULDERS: Final = ("left_shoulder", "right_shoulder")


class MotionSpace(StrEnum):
    CAMERA_2D = "camera_2d_image_heights"
    """Origin at the center of the picture. Both axes use the image height as their unit."""

    MODEL_3D = "model_3d_meters"
    """The model's 3D estimate around the hips. It has no position in the room."""

    BODY_2D = "body_2d_torso_lengths"
    BODY_3D = "body_3d_torso_lengths"


_BODY_SPACE: Final = {
    MotionSpace.CAMERA_2D: MotionSpace.BODY_2D,
    MotionSpace.MODEL_3D: MotionSpace.BODY_3D,
}


@dataclass(frozen=True, eq=False)
class MotionArrays:
    """Landmark positions over time. Arrays are read-only."""

    space: MotionSpace
    names: tuple[str, ...]
    frame_ids: NDArray[np.int64]
    timestamps_ms: NDArray[np.float64]
    positions: NDArray[np.float64]
    """Shape (frames, landmarks, 2 or 3). NaN where invalid."""
    valid: NDArray[np.bool_]
    """Shape (frames, landmarks)."""
    estimator: EstimatorMetadata
    unmirrored: bool
    """The source was a mirror view, and sides and directions were swapped back."""
    body_scale: float | None = None
    """Torso length used as the unit, in the unit of the source space. Body spaces only."""
    smoothing: str | None = None
    """The filter applied to the positions, or None for the estimator's own output."""
    version: str = NORMALIZATION_VERSION

    def __post_init__(self) -> None:
        frames, landmarks = len(self.timestamps_ms), len(self.names)
        if self.positions.shape[:2] != (frames, landmarks) or self.valid.shape != (
            frames,
            landmarks,
        ):
            raise ValueError("array shapes do not match the timestamps and names")
        if (
            not np.array_equal(np.isfinite(self.positions).all(axis=2), self.valid)
            or not np.isnan(self.positions[~self.valid]).all()
        ):
            raise ValueError("invalid landmarks must be NaN, and valid ones must be numbers")
        for array in (self.frame_ids, self.timestamps_ms, self.positions, self.valid):
            array.flags.writeable = False

    def of(self, name: str) -> NDArray[np.float64]:
        """One landmark over time, shape (frames, 2 or 3)."""
        return self.positions[:, self.names.index(name)]


def _to_arrays(sequence: PoseSequence, source: CoordinateSpace, space: MotionSpace) -> MotionArrays:
    if not sequence.frames:
        raise ValueError("the sequence has no frames")
    if len({frame.image.mirrored for frame in sequence.frames}) > 1:
        raise ValueError("a sequence cannot mix mirrored and normal frames")
    estimator = sequence.frames[0].estimator
    mirrored = sequence.frames[0].image.mirrored
    names = LANDMARK_NAMES[estimator.convention]
    dimensions = 2 if space is MotionSpace.CAMERA_2D else 3
    # In a mirror view the model names the dancer's left side "right". Store each point under
    # its true name, and flip x below so that directions are true as well.
    column = {name: names.index(mirror_name(name) if mirrored else name) for name in names}

    positions = np.full((len(sequence.frames), len(names), dimensions), np.nan)
    for row, frame in enumerate(sequence.frames):
        image = frame.image
        for name, point in frame.landmarks.get(source, {}).items():
            if not point.valid or point.x is None or point.y is None:
                continue
            if space is MotionSpace.CAMERA_2D:
                # One divisor for both axes. Dividing x by the width would bend every angle.
                values = [
                    (point.x - image.width / 2) / image.height,
                    (image.height / 2 - point.y) / image.height,
                ]
            else:
                if point.z is None:
                    continue
                values = [point.x, -point.y, -point.z]
            if mirrored:
                values[0] = -values[0]
            positions[row, column[name]] = values

    return MotionArrays(
        space=space,
        names=names,
        frame_ids=np.array([frame.frame_id for frame in sequence.frames], dtype=np.int64),
        timestamps_ms=np.array([frame.timestamp_ms for frame in sequence.frames]),
        positions=positions,
        valid=np.isfinite(positions).all(axis=2),
        estimator=estimator,
        unmirrored=mirrored,
    )


def camera_space(sequence: PoseSequence) -> MotionArrays:
    """2D positions in the picture, independent of its resolution and shape."""
    return _to_arrays(sequence, CoordinateSpace.IMAGE_PIXELS, MotionSpace.CAMERA_2D)


def model_space(sequence: PoseSequence) -> MotionArrays:
    """The model's 3D estimate. All values are missing if the estimator gives only 2D."""
    return _to_arrays(sequence, CoordinateSpace.MODEL_WORLD_METERS, MotionSpace.MODEL_3D)


def _midpoint(motion: MotionArrays, pair: tuple[str, str]) -> NDArray[np.float64]:
    """NaN in frames where either point is missing."""
    middle: NDArray[np.float64] = (motion.of(pair[0]) + motion.of(pair[1])) / 2
    return middle


def torso_lengths(motion: MotionArrays) -> NDArray[np.float64]:
    """Distance from mid-hips to mid-shoulders per frame. NaN if missing or near zero."""
    lengths = np.linalg.norm(_midpoint(motion, _SHOULDERS) - _midpoint(motion, _HIPS), axis=1)
    return np.where(lengths >= MIN_TORSO_LENGTH, lengths, np.nan)


def body_scale(motion: MotionArrays) -> float | None:
    """The median torso length of the recording, or None if it was never measurable.

    One value serves the whole recording because a torso looks shorter whenever it leans toward
    or away from the camera. Scaling each frame by itself would make the legs appear to grow in
    every forward bend.
    """
    lengths = torso_lengths(motion)
    usable = lengths[np.isfinite(lengths)]
    return float(np.median(usable)) if usable.size else None


def body_space(motion: MotionArrays, scale: float | None = None) -> MotionArrays:
    """Positions from the mid-hips, in torso lengths.

    A frame without both hips is entirely missing, because it has no origin. Pass `scale` to
    process live frames with a torso length measured earlier.
    """
    if motion.space not in _BODY_SPACE:
        raise ValueError(f"{motion.space} is already relative to the body")
    if scale is not None and not (np.isfinite(scale) and scale >= MIN_TORSO_LENGTH):
        raise ValueError("scale must be a positive torso length")
    unit = body_scale(motion) if scale is None else scale

    origin = _midpoint(motion, _HIPS)[:, np.newaxis]
    positions = (motion.positions - origin) / (np.nan if unit is None else unit)
    return replace(
        motion,
        space=_BODY_SPACE[motion.space],
        positions=positions,
        valid=np.isfinite(positions).all(axis=2),
        body_scale=unit,
    )
