"""Canonical pose data shared by every estimator."""

from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention

SCHEMA_VERSION: Final = "1"


class _Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class CoordinateSpace(StrEnum):
    IMAGE_PIXELS = "image_pixels"
    """2D pixels in the upright image: origin top left, x right, y down."""

    MODEL_WORLD_METERS = "model_world_meters"
    """3D position estimated by the model around the hips. Not measured depth."""


class Landmark(_Contract):
    """One point. An invalid point has no coordinates, so it cannot be used by accident."""

    x: float | None = None
    y: float | None = None
    z: float | None = None
    score: float | None = None
    """The estimator's own confidence value. Not comparable across estimators."""
    valid: bool

    @model_validator(mode="after")
    def _coordinates_match_validity(self) -> Self:
        if self.valid and (self.x is None or self.y is None):
            raise ValueError("a valid landmark needs x and y")
        if not self.valid and (self.x, self.y, self.z) != (None, None, None):
            raise ValueError("an invalid landmark must not carry coordinates")
        return self


class ImageInfo(_Contract):
    """The image the estimator saw, after rotation to upright."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    rotation_applied_degrees: Literal[0, 90, 180, 270] = 0
    """Clockwise rotation applied to the source to make it upright."""
    mirrored: bool = False
    """Whether the image is a mirror view, so its left and right are swapped."""


class EstimatorMetadata(_Contract):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    model: str = Field(min_length=1)
    convention: LandmarkConvention
    execution_provider: str = Field(min_length=1)
    """The provider actually in use, not the one requested."""


class PoseFrame(_Contract):
    frame_id: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0)
    """Time since the start of the recording."""
    image: ImageInfo
    estimator: EstimatorMetadata
    person_detected: bool
    landmarks: dict[CoordinateSpace, dict[str, Landmark]]

    @model_validator(mode="after")
    def _landmarks_are_consistent(self) -> Self:
        if not self.person_detected and self.landmarks:
            raise ValueError("a frame without a person must not contain landmarks")
        if self.person_detected and CoordinateSpace.IMAGE_PIXELS not in self.landmarks:
            raise ValueError("a detected person needs image landmarks")

        known = set(LANDMARK_NAMES[self.estimator.convention])
        for space, points in self.landmarks.items():
            if unknown := points.keys() - known:
                raise ValueError(f"not in {self.estimator.convention}: {sorted(unknown)}")
            needs_depth = space is CoordinateSpace.MODEL_WORLD_METERS
            for name, point in points.items():
                if point.valid and (point.z is not None) != needs_depth:
                    raise ValueError(f"{name}: wrong number of dimensions for {space}")
        return self


class PoseSequence(_Contract):
    schema_version: Literal["1"] = SCHEMA_VERSION
    source_fps: float | None = Field(default=None, gt=0)
    sampling_policy: str = Field(min_length=1)
    """How frames were chosen or dropped, for example "every_frame"."""
    frames: tuple[PoseFrame, ...]

    @model_validator(mode="after")
    def _frames_are_ordered_and_compatible(self) -> Self:
        for previous, current in zip(self.frames, self.frames[1:], strict=False):
            if current.timestamp_ms <= previous.timestamp_ms:
                raise ValueError("timestamps must increase")
            if current.frame_id <= previous.frame_id:
                raise ValueError("frame IDs must increase")
            if current.estimator != previous.estimator:
                raise ValueError("a sequence must use one estimator and version")
        return self
