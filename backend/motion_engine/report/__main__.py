"""Describe the movement in a video as a private page on this computer.

From the backend directory: python -m motion_engine.report VIDEO
"""

import argparse
import sys
from pathlib import Path
from typing import Final

from motion_engine.contracts.pose import PoseSequence
from motion_engine.pose.base import PoseEstimator
from motion_engine.pose.factory import ESTIMATOR_NAMES, create_estimator
from motion_engine.pose.video import DecodeReport, VideoError, VideoReader
from motion_engine.report.data import report_data
from motion_engine.report.page import render
from motion_engine.summary.metrics import summarize_motion

DEFAULT_OUTPUT_DIR: Final = Path(__file__).resolve().parents[3] / "data" / "reports"


def read_poses(
    source: Path, estimator: PoseEstimator, *, mirrored: bool = False
) -> tuple[PoseSequence, DecodeReport]:
    with VideoReader(source, mirrored=mirrored) as video:
        frames = tuple(estimator.estimate(frame) for frame in video)
        if not frames:
            raise VideoError(f"no readable frames in {source.name}")
        sequence = PoseSequence(
            source_fps=video.average_fps, sampling_policy="every_frame", frames=frames
        )
        return sequence, video.report


def reading_problems(report: DecodeReport) -> list[str]:
    notes = []
    if report.undecodable:
        notes.append(f"{report.undecodable} damaged frames were skipped.")
    if report.bad_timestamps:
        notes.append(f"{report.bad_timestamps} frames with wrong times were skipped.")
    if report.ended_early:
        notes.append("The video ended before its declared length. The file may be damaged.")
    return notes


def write_report(
    source: Path, output: Path, estimator: PoseEstimator, *, mirrored: bool = False
) -> None:
    """Analyze the video and write the page. `output` appears only if all goes well."""
    sequence, decoded = read_poses(source, estimator, mirrored=mirrored)
    data = report_data(
        summarize_motion(sequence), title=source.name, notes=reading_problems(decoded)
    )
    page = render(data, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".{output.stem}.partial.html")
    try:
        partial.write_text(page, encoding="utf-8")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Describe the movement in a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--estimator", choices=ESTIMATOR_NAMES, default="mediapipe")
    parser.add_argument("--output", type=Path, help="an .html path; default: data/reports/")
    parser.add_argument("--mirrored", action="store_true", help="the video is a mirror view")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(arguments)

    output: Path = (
        args.output or DEFAULT_OUTPUT_DIR / f"{args.video.stem}_{args.estimator}.html"
    ).resolve()
    if output.suffix.lower() != ".html":
        parser.error("the output must be an .html file")
    if output.exists() and not args.overwrite:
        parser.error(f"{output} already exists; use --overwrite to replace it")

    try:
        with create_estimator(args.estimator) as estimator:
            write_report(args.video, output, estimator, mirrored=args.mirrored)
    except (FileNotFoundError, VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"Saved {output}")
    print("It shows a dancer's private data. Git ignores data/, so keep it there.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
