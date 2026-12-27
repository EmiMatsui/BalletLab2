"""Parts of a recording. Labels describe visible motion, not steps or quality."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

SEGMENTATION_VERSION: Final = "1"


class Primitive(StrEnum):
    FLEXION = "flexion"
    """A joint angle gets smaller in the picture."""
    EXTENSION = "extension"
    RAISING = "raising"
    LOWERING = "lowering"
    TURNING = "turning"
    """The shoulders appear to narrow, widen or cross over. A sign of a turn, not a measured one."""
    TRANSLATION = "translation"
    """The hips move across or up and down the picture."""
    MOVING = "moving"
    """Something in the body moves. Used for the whole body only."""
    HOLD = "hold"
    UNKNOWN = "unknown"


class Reason(StrEnum):
    """Why a part is unknown."""

    MISSING = "missing"
    """Points were not visible, or not reliable enough to measure."""
    TOO_SHORT = "too_short"
    """No movement, but too brief to call a hold, such as a change of direction."""
    SLOW_CHANGE = "slow_change"
    """Too slow to count as moving, yet the value drifted too far for a hold."""


@dataclass(frozen=True)
class Segment:
    track: str
    """The metric this came from, or "body"."""
    label: Primitive
    start_ms: float
    """Time of the first frame."""
    end_ms: float
    """Time of the last frame."""
    first_index: int
    last_index: int
    coverage: float
    """Share of its frames with a measured value."""
    change: float | None = None
    """Value at the end minus value at the start, in the unit of the track."""
    reason: Reason | None = None
    version: str = SEGMENTATION_VERSION

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass(frozen=True)
class Repetition:
    """The same back-and-forth movement several times in a row."""

    track: str
    start_ms: float
    end_ms: float
    count: int
    typical_period_ms: float
    typical_change: float
    version: str = SEGMENTATION_VERSION
