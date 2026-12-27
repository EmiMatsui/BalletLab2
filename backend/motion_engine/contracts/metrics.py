"""Summary numbers, always with the evidence behind them.

These describe what was measured in the picture. They never say whether a movement was correct.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.contracts.pose import EstimatorMetadata
from motion_engine.contracts.segments import Repetition, Segment
from motion_engine.preprocessing.normalize import MotionSpace

METRIC_VERSION: Final = "1"


class Statistic(StrEnum):
    MINIMUM = "minimum"
    MAXIMUM = "maximum"
    RANGE = "range"
    """Maximum minus minimum."""
    MEDIAN = "median"
    FASTEST = "fastest"
    """The steepest change per second. Negative when the value was falling."""
    CHANGE = "change"
    """Value at the end of a movement minus value at its start."""
    SPREAD = "spread"
    """Width of the middle 90% of values. Includes the jitter of the pose model."""


class Reliability(StrEnum):
    """How much measured evidence there is. It does not say how accurate the pose model is."""

    USABLE = "usable"
    LIMITED = "limited"
    UNAVAILABLE = "unavailable"


class Issue(StrEnum):
    NOT_MEASURED = "not_measured"
    LOW_COVERAGE = "low_coverage"
    """Too few frames had a value, so no number is given."""
    TOO_SHORT = "too_short"
    PARTLY_MISSING = "partly_missing"
    """Some frames had no value. A larger or smaller value may have been missed there."""
    UNVERIFIED_POINTS = "unverified_points"
    """Uses points that this pose model has been seen to misplace."""


@dataclass(frozen=True)
class MetricResult:
    metric: str
    statistic: Statistic
    value: float | None
    unit: Unit
    space: MotionSpace
    coverage: float
    """Share of frames in the interval with a measured value."""
    reliability: Reliability
    issues: tuple[Issue, ...]
    start_ms: float
    end_ms: float
    at_ms: float | None
    """When it happened, for statistics that belong to one moment."""
    estimator: EstimatorMetadata
    smoothing: str | None
    feature_version: str
    version: str = METRIC_VERSION

    def __post_init__(self) -> None:
        if (self.value is None) != (self.reliability is Reliability.UNAVAILABLE):
            raise ValueError("a result has no value exactly when it is unavailable")
        if (self.reliability is Reliability.USABLE) == bool(self.issues):
            raise ValueError("limited and unavailable results need a reason, usable ones have none")


@dataclass(frozen=True)
class Evidence:
    """One movement or hold, with its time in the recording. Feedback can refer to its ID."""

    id: str
    segment: Segment
    results: tuple[MetricResult, ...]


@dataclass(frozen=True)
class RecordingQuality:
    frames: int
    duration_ms: float
    frames_per_second: float | None
    person_coverage: float
    """Share of frames in which a person was found."""
    longest_without_person_ms: float


@dataclass(frozen=True, eq=False)
class MotionSummary:
    quality: RecordingQuality
    features: dict[str, FeatureSeries]
    metrics: dict[str, dict[Statistic, MetricResult]]
    """Results for the whole recording."""
    tracks: dict[str, list[Segment]]
    body: list[Segment]
    evidence: list[Evidence]
    repetitions: list[Repetition]
