"""Compare a video with a stored reference.

From the backend directory: python -m motion_engine.comparison ref-001 VIDEO --view front
Nothing is saved.
"""

import argparse
import sys
from pathlib import Path
from typing import Final

from motion_engine.comparison.compare import Recording, compare
from motion_engine.contracts.comparison import (
    Caution,
    ComparisonResult,
    PhaseMatch,
    PhasePair,
    Refusal,
)
from motion_engine.contracts.segments import Primitive
from motion_engine.media import View
from motion_engine.pose.factory import create_estimator, estimator_name
from motion_engine.pose.sequence import read_poses
from motion_engine.pose.video import VideoError
from motion_engine.references.library import (
    LIBRARY_DIR,
    ReferenceError,
    load_library,
    load_reference,
)

REFUSALS: Final = {
    Refusal.DIFFERENT_POSE_MODEL: "The pose model or its version is not the one used for the "
    "reference. Add the reference video again with the current version.",
    Refusal.DIFFERENT_VIEW: "The camera views are different, so the angles cannot be compared.",
    Refusal.VIEW_NOT_COMPARABLE: "The camera view is unknown or changes during a recording.",
    Refusal.NOT_ENOUGH_VISIBLE: "Too little of the dancer is visible in one of the recordings.",
    Refusal.NO_MATCH_IN_TIME: "No way was found to match the two recordings in time.",
    Refusal.TOO_LONG: "The recordings are too long to compare. Use shorter ones.",
}
CAUTIONS: Final = {
    Caution.TIMING_AT_LIMIT: "The timing differs so much that the match may be wrong in places.",
    Caution.PARTLY_HIDDEN: "Part of the dancer was hidden, so some moments or angles are missing.",
}
_MATCHES: Final = {
    PhaseMatch.SPLIT: "done in several parts in the attempt",
    PhaseMatch.MERGED: "joined with another part in the attempt",
    PhaseMatch.ONLY_IN_REFERENCE: "not found in the attempt",
    PhaseMatch.ONLY_IN_ATTEMPT: "found only in the attempt",
}


def _seconds(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}"


def _name(metric: str) -> str:
    return metric.replace("_", " ").replace("elevation", "height").capitalize()


def _part(pair: PhasePair) -> str:
    where = pair.reference or pair.attempt
    assert where is not None
    times = f"{_seconds(where.start_ms)} to {_seconds(where.end_ms)} s"
    line = f"  {times:<15} {_name(pair.track)}, {pair.label}: "
    change = pair.duration_difference_ms
    if change is None or pair.reference is None or pair.attempt is None:
        return line + _MATCHES[pair.match]
    lengths = f"{_seconds(pair.reference.duration_ms)} s, then {_seconds(pair.attempt.duration_ms)}"
    return f"{line}{lengths} s ({change / 1000:+.1f})"


def describe(result: ComparisonResult) -> str:
    timing = result.timing
    lines = [
        "Compared: "
        + ", ".join(
            f"{name} {_seconds(part.start_ms)} to {_seconds(part.end_ms)} s"
            for name, part in (("reference", result.reference), ("attempt", result.attempt))
        ),
        *(f"Caution: {CAUTIONS[caution]}" for caution in result.cautions),
        "",
        "Shape, at matched moments (attempt minus reference, in degrees)",
        f"  {'':<27}{'typical':>8}{'largest':>9}   at, reference / attempt",
    ]
    for item in result.differences:
        if item.typical is None or item.largest is None:
            lines.append(f"  {_name(item.metric):<27}{'-':>8}{'-':>9}   too often hidden")
            continue
        times = f"{_seconds(item.largest_reference_ms)} s / {_seconds(item.largest_attempt_ms)} s"
        lines.append(
            f"  {_name(item.metric):<27}{item.typical:>8.0f}{item.largest:>+9.0f}   {times}"
        )
    lines += ["", "Timing", f"  The attempt took {timing.duration_ratio:.2f} times as long."]
    if timing.largest_offset_ms is None:
        lines.append("  No angle moved enough in both to compare when things happen.")
    else:
        later = "later" if timing.largest_offset_ms > 0 else "earlier"
        lines.append(
            f"  Apart from that, it was at most {_seconds(abs(timing.largest_offset_ms))} s {later}"
            f" (at {_seconds(timing.largest_attempt_ms)} s in the attempt)."
        )
        lines.append("  Under about 0.3 s, a difference in timing means little.")
    lines += ["", "Length of each movement, reference then attempt"]
    moves = [p for p in result.phases if p.track != "body" and p.label is not Primitive.HOLD]
    moves.sort(key=lambda p: (p.reference or p.attempt or result.reference).start_ms)
    lines += [_part(pair) for pair in moves] or ["  No complete movement was found."]
    return "\n".join(lines)


def main(arguments: list[str] | None = None, *, folder: Path = LIBRARY_DIR) -> int:
    parser = argparse.ArgumentParser(description="Compare a video with a stored reference.")
    parser.add_argument("reference_id", help="such as ref-001")
    parser.add_argument("video", type=Path)
    parser.add_argument("--version", type=int, help="reference version; default: the newest")
    parser.add_argument("--view", required=True, choices=[view.value for view in View])
    parser.add_argument("--mirrored", action="store_true", help="the video is a mirror view")
    parser.add_argument(
        "--camera", choices=["fixed", "moving"], help="leave out if you do not know"
    )
    args = parser.parse_args(arguments)

    try:
        stored, poses = load_reference(folder, args.reference_id, args.version)
        label = load_library(folder).get(args.reference_id).label
        # The same model as the reference, because others give different angles.
        with create_estimator(estimator_name(stored.analysis.estimator)) as estimator:
            sequence, _ = read_poses(args.video, estimator, mirrored=args.mirrored)
    except (FileNotFoundError, ReferenceError, VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    comparison = compare(
        Recording(poses, stored.camera.view, stored.camera.moving),
        Recording(
            sequence, View(args.view), None if args.camera is None else args.camera == "moving"
        ),
    )
    print(f"{args.reference_id} version {stored.version}" + (f", {label}" if label else ""))
    if comparison.result is None:
        print("These recordings were not compared:")
        print("\n".join(f"  {REFUSALS[refusal]}" for refusal in comparison.refusals))
        return 1
    print(describe(comparison.result))
    print("\nDifferences are not mistakes. A few degrees come from the pose model alone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
