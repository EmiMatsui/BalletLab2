"""Facts about a video file and the permission to use it. Shared by clips and references."""

import hashlib
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from motion_engine.pose.video import VideoError, VideoReader


class View(StrEnum):
    FRONT = "front"
    BACK = "back"
    SIDE = "side"
    DIAGONAL = "diagonal"
    CHANGING = "changing"
    UNKNOWN = "unknown"


class Source(StrEnum):
    OWN_RECORDING = "own_recording"
    SHARED_WITH_ME = "shared_with_me"
    LICENSED = "licensed"


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Permission(Record):
    """Why this video may be used. Everyone visible in it must have agreed."""

    source: Source
    confirmed_on: date
    note: str | None = None
    """Who agreed and to what, or the license and where it is published."""

    @model_validator(mode="after")
    def _others_material_needs_a_note(self) -> Self:
        if self.source is not Source.OWN_RECORDING and not (self.note or "").strip():
            raise ValueError(f"a note is required when the source is {self.source}")
        return self


class Measured(Record):
    """Read from the file, never typed in."""

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    rotation_applied_degrees: Literal[0, 90, 180, 270]
    duration_ms: float = Field(ge=0)
    """Time from the first readable frame to the last."""
    average_fps: float | None = Field(gt=0)
    frames: int = Field(gt=0)
    damaged_frames: int = Field(ge=0)
    ended_early: bool


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(error: ValidationError) -> str:
    return "\n".join(
        f"  {'.'.join(str(part) for part in item['loc']) or 'file'}: {item['msg']}"
        for item in error.errors()
    )


def measure(path: Path) -> Measured:
    """Read the whole video once. Only one frame is in memory at a time."""
    with VideoReader(path) as video:
        first = last = None
        for frame in video:
            first = first or frame.info
            last = frame.timestamp_ms
        if first is None or last is None:
            raise VideoError(f"no readable frames in {path.name}")
        return Measured(
            sha256=file_digest(path),
            width=first.width,
            height=first.height,
            rotation_applied_degrees=video.rotation_applied_degrees,
            duration_ms=round(last, 3),
            average_fps=video.average_fps,
            frames=video.report.decoded,
            damaged_frames=video.report.undecodable + video.report.bad_timestamps,
            ended_early=video.report.ended_early,
        )
