"""Write a copy of a video with the estimated skeleton drawn on it.

From the backend directory: python -m motion_engine.pose.preview VIDEO
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from motion_engine.pose.base import PoseEstimator
from motion_engine.pose.overlay import draw_pose, missing_body_landmarks
from motion_engine.pose.video import DecodeReport, VideoError, VideoReader

DEFAULT_OUTPUT_DIR: Final = Path(__file__).resolve().parents[3] / "data" / "previews"
_MAX_SIDE: Final = 1280
_MAX_FPS: Final = 60.0
_FALLBACK_FPS: Final = 30.0


def preview_size(width: int, height: int) -> tuple[int, int]:
    """Fit within the maximum size. H.264 needs even dimensions."""
    scale = min(1.0, _MAX_SIDE / max(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


class PreviewWriter:
    """Write frames at a constant rate, holding each one until the next is due.

    This keeps playback speed correct for uneven source timing. When source frames are closer
    together than the output rate allows, some are left out of the preview.
    """

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self._interval_ms = 1000 / fps
        self._size = size
        self._written = 0
        self._held: NDArray[np.uint8] | None = None
        self._writer = cv2.VideoWriter(
            str(path), cv2.CAP_AVFOUNDATION, cv2.VideoWriter.fourcc(*"avc1"), fps, size
        )
        if not self._writer.isOpened():
            raise VideoError(f"cannot write {path}")

    def add(self, rgb: NDArray[np.uint8], timestamp_ms: float) -> None:
        self._hold_until(round(timestamp_ms / self._interval_ms))
        self._held = cast(NDArray[np.uint8], cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def _hold_until(self, output_index: int) -> None:
        while self._held is not None and self._written < output_index:
            self._writer.write(self._held)
            self._written += 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._hold_until(self._written + 1)
        self._writer.release()


@dataclass
class PreviewSummary:
    decode: DecodeReport
    without_person: int = 0
    with_missing_points: int = 0


def write_preview(
    source: Path, output: Path, estimator: PoseEstimator, *, mirrored: bool = False
) -> PreviewSummary:
    """Estimate every frame and write the preview. `output` appears only if all goes well."""
    partial = output.with_name(f".{output.stem}.partial.mp4")
    try:
        with VideoReader(source, mirrored=mirrored) as video:
            summary = PreviewSummary(decode=video.report)
            frames = iter(video)
            frame = next(frames, None)
            if frame is None:
                raise VideoError(f"no readable frames in {source.name}")
            size = preview_size(frame.info.width, frame.info.height)
            fps = min(video.average_fps or _FALLBACK_FPS, _MAX_FPS)
            output.parent.mkdir(parents=True, exist_ok=True)
            with PreviewWriter(partial, fps, size) as writer:
                while frame is not None:
                    pose = estimator.estimate(frame)
                    if not pose.person_detected:
                        summary.without_person += 1
                    elif missing_body_landmarks(pose):
                        summary.with_missing_points += 1
                    small = cv2.resize(frame.rgb, size, interpolation=cv2.INTER_AREA)
                    drawn = draw_pose(cast(NDArray[np.uint8], small), pose)
                    writer.add(drawn, frame.timestamp_ms)
                    frame = next(frames, None)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return summary


def _create_estimator(name: str) -> PoseEstimator:
    # Imported on demand so only the chosen model's libraries use memory.
    if name == "rtmw":
        from motion_engine.pose.rtmw_estimator import RtmwPoseEstimator

        return RtmwPoseEstimator()
    from motion_engine.pose.mediapipe_estimator import MediaPipePoseEstimator

    return MediaPipePoseEstimator()


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the estimated skeleton on a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--estimator", choices=("mediapipe", "rtmw"), default="mediapipe")
    parser.add_argument("--output", type=Path, help="an .mp4 path; default: data/previews/")
    parser.add_argument("--mirrored", action="store_true", help="the video is a mirror view")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(arguments)

    output: Path = (
        args.output or DEFAULT_OUTPUT_DIR / f"{args.video.stem}_{args.estimator}.mp4"
    ).resolve()
    if output.suffix.lower() != ".mp4":
        parser.error("the output must be an .mp4 file")
    if output == args.video.resolve():
        parser.error("the output must not replace the source video")
    if output.exists() and not args.overwrite:
        parser.error(f"{output} already exists; use --overwrite to replace it")

    try:
        with _create_estimator(args.estimator) as estimator:
            summary = write_preview(args.video, output, estimator, mirrored=args.mirrored)
    except (FileNotFoundError, VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    decode = summary.decode
    print(f"Saved {output}")
    print(f"Frames read: {decode.decoded}")
    print(f"  no person detected: {summary.without_person}")
    print(f"  some body points missing: {summary.with_missing_points}")
    if decode.undecodable or decode.bad_timestamps:
        print(f"  skipped as damaged: {decode.undecodable}")
        print(f"  skipped for bad timestamps: {decode.bad_timestamps}")
    if decode.ended_early:
        print("Warning: the video ended before its declared length. The file may be damaged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
