"""The interface every pose estimator implements, and helpers they share."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from motion_engine.contracts.pose import EstimatorMetadata, ImageInfo, Landmark, PoseFrame


@dataclass(frozen=True, eq=False)
class VideoFrame:
    """One upright RGB image with its place in the recording."""

    rgb: NDArray[np.uint8]
    frame_id: int
    timestamp_ms: float
    rotation_applied_degrees: Literal[0, 90, 180, 270] = 0
    mirrored: bool = False

    def __post_init__(self) -> None:
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("expected an 8-bit RGB image of shape (height, width, 3)")

    @property
    def info(self) -> ImageInfo:
        height, width = self.rgb.shape[:2]
        return ImageInfo(
            width=width,
            height=height,
            rotation_applied_degrees=self.rotation_applied_degrees,
            mirrored=self.mirrored,
        )


class PoseEstimator(Protocol):
    """Estimates one person per frame. Use as a context manager to release the model."""

    @property
    def metadata(self) -> EstimatorMetadata: ...

    def estimate(self, frame: VideoFrame) -> PoseFrame:
        """Estimate one frame. Timestamps must increase until reset() is called."""
        ...

    def reset(self) -> None:
        """Forget tracking state before starting an unrelated recording."""
        ...

    def close(self) -> None: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...


def image_landmark(
    x: float, y: float, score: float, *, min_score: float, image: ImageInfo
) -> Landmark:
    """Build an image landmark, dropping coordinates that are unreliable or off-image."""
    kept_score = score if math.isfinite(score) else None
    usable = (
        kept_score is not None
        and kept_score >= min_score
        and 0 <= x < image.width
        and 0 <= y < image.height
    )
    if not usable:
        return Landmark(valid=False, score=kept_score)
    return Landmark(x=x, y=y, score=kept_score, valid=True)


def largest_box(boxes: Sequence[Sequence[float]]) -> Sequence[float] | None:
    """Choose the subject among (x1, y1, x2, y2) person boxes."""
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
