"""One measurement over time."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.pose import EstimatorMetadata
from motion_engine.preprocessing.normalize import MotionSpace

FEATURE_VERSION: Final = "1"


class Unit(StrEnum):
    DEGREES = "degrees"
    DEGREES_PER_SECOND = "degrees/s"
    DEGREES_PER_SECOND_SQUARED = "degrees/s^2"
    TORSO_LENGTHS = "torso_lengths"
    TORSO_LENGTHS_PER_SECOND = "torso_lengths/s"
    TORSO_LENGTHS_PER_SECOND_SQUARED = "torso_lengths/s^2"


@dataclass(frozen=True, eq=False)
class FeatureSeries:
    """Values are NaN and marked invalid when they could not be measured. Arrays are read-only."""

    metric: str
    unit: Unit
    space: MotionSpace
    frame_ids: NDArray[np.int64]
    timestamps_ms: NDArray[np.float64]
    values: NDArray[np.float64]
    estimator: EstimatorMetadata
    circular: bool = False
    """Values wrap around, so 179 and -179 degrees are 2 degrees apart."""
    smoothing: str | None = None
    """The filter applied to the landmarks before measuring."""
    version: str = FEATURE_VERSION

    def __post_init__(self) -> None:
        if not self.values.shape == self.timestamps_ms.shape == self.frame_ids.shape:
            raise ValueError("values, timestamps and frame IDs must have the same length")
        if np.isinf(self.values).any():
            raise ValueError(f"{self.metric} contains infinite values")
        self.values.flags.writeable = False

    @property
    def valid(self) -> NDArray[np.bool_]:
        return np.isfinite(self.values)

    @property
    def coverage(self) -> float:
        """Share of frames with a value, from 0 to 1. Low coverage means weak evidence."""
        return float(self.valid.mean()) if self.values.size else 0.0
