"""Read a video one frame at a time, with real timestamps and upright orientation."""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Self, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from motion_engine.pose.base import VideoFrame

# Stop looking for a readable frame after this many failures in a row.
_MAX_CONSECUTIVE_FAILURES: Final = 60

Rotation = Literal[0, 90, 180, 270]


class VideoError(Exception):
    """The file cannot be read as a video."""


@dataclass
class DecodeReport:
    """What happened while reading. Complete once iteration has finished."""

    decoded: int = 0
    undecodable: int = 0
    """Damaged frames that were skipped, with readable frames after them."""
    bad_timestamps: int = 0
    """Frames dropped because their time was not later than the previous frame's."""
    ended_early: bool = False
    """Reading stopped before the number of frames the file declares."""


class VideoReader:
    """Iterate once over the frames of a video file. Holds one frame at a time.

    Timestamps come from the file, not from the frame rate, because phone video often has
    uneven timing. They are relative to the first readable frame. Skipped frames leave a gap
    in `frame_id`.
    """

    def __init__(self, path: Path, *, mirrored: bool = False) -> None:
        if not path.is_file():
            raise FileNotFoundError(path)
        self._mirrored = mirrored
        self._capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not self._capture.isOpened():
            raise VideoError(f"cannot open {path.name}: not a supported video, or damaged")
        self._capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

        rotation = round(self._capture.get(cv2.CAP_PROP_ORIENTATION_META)) % 360
        if rotation not in (0, 90, 180, 270):
            self.close()
            raise VideoError(f"unsupported rotation of {rotation} degrees in {path.name}")
        self.rotation_applied_degrees = cast(Rotation, rotation)

        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self.average_fps = fps if math.isfinite(fps) and fps > 0 else None
        self._declared_frames = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.report = DecodeReport()
        self._started = False

    def __iter__(self) -> Iterator[VideoFrame]:
        if self._started:
            raise RuntimeError("a VideoReader can only be read once; open the file again")
        self._started = True
        return self._frames()

    def _frames(self) -> Iterator[VideoFrame]:
        report = self.report
        first_ms: float | None = None
        previous_ms = -math.inf
        frame_id = 0
        failures = 0
        while failures < _MAX_CONSECUTIVE_FAILURES:
            # A failed read can mean one damaged frame or the end of the file. Only a later
            # success tells them apart, so keep trying up to the declared length.
            ok, bgr = self._capture.read()
            if not ok:
                failures += 1
                frame_id += 1
                if frame_id >= self._declared_frames:
                    break
                continue
            report.undecodable += failures
            failures = 0

            position_ms = self._capture.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(position_ms) or position_ms <= previous_ms:
                report.bad_timestamps += 1
            else:
                previous_ms = position_ms
                if first_ms is None:
                    first_ms = position_ms
                report.decoded += 1
                yield VideoFrame(
                    rgb=cast(NDArray[np.uint8], cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                    frame_id=frame_id,
                    timestamp_ms=position_ms - first_ms,
                    rotation_applied_degrees=self.rotation_applied_degrees,
                    mirrored=self._mirrored,
                )
            frame_id += 1
        report.ended_early = frame_id - failures < self._declared_frames

    def close(self) -> None:
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
