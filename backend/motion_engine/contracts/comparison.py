"""What differs between a reference and an attempt.

How alike the positions are, when things happen and how long each part lasts are kept apart. They
are never combined into one score. A difference is not a mistake.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.segments import Primitive

COMPARISON_VERSION: Final = "1"


class Refusal(StrEnum):
    """Why two recordings were not compared."""

    DIFFERENT_POSE_MODEL = "different_pose_model"
    DIFFERENT_VIEW = "different_view"
    VIEW_NOT_COMPARABLE = "view_not_comparable"
    """The view is unknown, or changes during the recording."""
    NOT_ENOUGH_VISIBLE = "not_enough_visible"
    NO_MATCH_IN_TIME = "no_match_in_time"
    """Long missing parts, or too little measured in both at the same moments."""
    TOO_LONG = "too_long"


class Caution(StrEnum):
    TIMING_AT_LIMIT = "timing_at_limit"
    """One performance is so far ahead or behind that the match may be cut short."""
    PARTLY_HIDDEN = "partly_hidden"
    """Some frames could not be used, or some measurements were left out."""


@dataclass(frozen=True)
class Interval:
    """Times in the original recording."""

    start_ms: float
    end_ms: float

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class MeasurementDifference:
    """Attempt minus reference at matched moments, in degrees. None if it was too often hidden."""

    metric: str
    typical: float | None
    """Median size of the difference, without its direction. Jitter alone gives a few degrees."""
    largest: float | None
    """With its direction: above zero means the attempt had the larger value."""
    largest_reference_ms: float | None
    largest_attempt_ms: float | None
    reference_coverage: float
    attempt_coverage: float


@dataclass(frozen=True)
class Timing:
    """When things happen, once the overall difference in speed is taken out."""

    duration_ratio: float
    """Time from first to last movement, attempt divided by reference. Above 1 is slower."""
    typical_offset_ms: float | None
    """Median size. None if no angle moved in both. Only moments with movement count,
    because every moment of a hold looks the same."""
    largest_offset_ms: float | None
    """Above zero means the attempt was later than an even change of speed would give."""
    largest_reference_ms: float | None
    largest_attempt_ms: float | None


class PhaseMatch(StrEnum):
    MATCHED = "matched"
    SPLIT = "split"
    """One part of the reference is several parts in the attempt."""
    MERGED = "merged"
    """Several parts of the reference are one part in the attempt."""
    ONLY_IN_REFERENCE = "only_in_reference"
    ONLY_IN_ATTEMPT = "only_in_attempt"


@dataclass(frozen=True)
class PhasePair:
    track: str
    label: Primitive
    match: PhaseMatch
    reference: Interval | None
    attempt: Interval | None
    """Found in the attempt by itself, not copied from the reference through the match."""

    @property
    def duration_difference_ms(self) -> float | None:
        """Attempt minus reference. Only for one part matched with one part."""
        if self.match is not PhaseMatch.MATCHED or not self.reference or not self.attempt:
            return None
        return self.attempt.duration_ms - self.reference.duration_ms


@dataclass(frozen=True, eq=False)
class ComparisonResult:
    reference: Interval
    """The part that was compared. Stillness before and after the movement is left out."""
    attempt: Interval
    distance: float
    """Average difference over all measurements, in degrees. Not a score or a probability."""
    differences: tuple[MeasurementDifference, ...]
    timing: Timing
    phases: tuple[PhasePair, ...]
    matched_ms: NDArray[np.float64]
    """Times that belong together in the original recordings, shape (pairs, 2), reference first."""
    cautions: tuple[Caution, ...]


@dataclass(frozen=True, eq=False)
class Comparison:
    """Has a result exactly when nothing was refused."""

    refusals: tuple[Refusal, ...]
    result: ComparisonResult | None
    version: str = COMPARISON_VERSION

    def __post_init__(self) -> None:
        if (self.result is None) != bool(self.refusals):
            raise ValueError("a comparison has either a result or a reason for refusing")
