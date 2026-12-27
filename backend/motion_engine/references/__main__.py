"""Manage the private library of reference performances.

From the backend directory: python -m motion_engine.references --help
"""

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from motion_engine.media import Permission, Source, View, describe
from motion_engine.pose.factory import ESTIMATOR_NAMES, create_estimator
from motion_engine.pose.video import VideoError
from motion_engine.references.library import (
    LIBRARY_DIR,
    CameraContext,
    ExpertApproval,
    Reference,
    ReferenceDescription,
    ReferenceError,
    ReferenceVersion,
    find_problems,
    load_library,
    register,
    remove,
    video_problem,
)

_LOW_COVERAGE: Final = 0.9


def _add_recording_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("video", type=Path)
    command.add_argument("--label", help="your name for the movement; leave out if unknown")
    command.add_argument("--view", required=True, choices=[view.value for view in View])
    command.add_argument("--mirrored", action="store_true", help="the video is a mirror view")
    command.add_argument(
        "--camera", choices=["fixed", "moving"], help="leave out if you do not know"
    )
    command.add_argument("--estimator", choices=ESTIMATOR_NAMES, default="mediapipe")
    command.add_argument("--source", required=True, choices=[source.value for source in Source])
    command.add_argument("--note", help="who agreed and to what, or the license")
    command.add_argument(
        "--i-have-permission",
        action="store_true",
        required=True,
        help="confirm that everyone visible agreed to this use",
    )
    command.add_argument(
        "--expert-approved-by",
        metavar="WHO",
        help='who confirmed that this is a good example, such as "my teacher"',
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage the private reference performances.")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_recording_options(commands.add_parser("add", help="add a new reference"))
    update = commands.add_parser("update", help="add a newer recording to a reference")
    update.add_argument("reference_id")
    _add_recording_options(update)
    delete = commands.add_parser("remove", help="delete a reference, but not its videos")
    delete.add_argument("reference_id")
    commands.add_parser("list", help="show the references and check their files")
    return parser


def _register(args: argparse.Namespace, folder: Path) -> Reference:
    today = date.today()
    approver = args.expert_approved_by
    description = ReferenceDescription(
        camera=CameraContext(
            view=args.view,
            mirrored=args.mirrored,
            moving=None if args.camera is None else args.camera == "moving",
        ),
        permission=Permission(source=args.source, confirmed_on=today, note=args.note),
        expert_approval=None
        if approver is None
        else ExpertApproval(approved_by=approver, recorded_on=today),
    )
    with create_estimator(args.estimator) as estimator:
        return register(
            folder,
            args.video,
            description,
            estimator,
            label=args.label,
            reference_id=getattr(args, "reference_id", None),
        )


def _describe_version(item: ReferenceVersion) -> str:
    camera = item.camera
    moving = {True: "moving", False: "fixed", None: "unknown"}[camera.moving]
    approval = item.expert_approval
    return (
        f"  version {item.version}: {item.camera.view} view"
        + (", mirrored" if camera.mirrored else "")
        + f", camera {moving}, {item.quality.duration_ms / 1000:.1f} s"
        + f", dancer found in {item.quality.person_coverage:.0%}"
        + f", {item.analysis.estimator.name}"
        + (f", approved by {approval.approved_by}" if approval else ", personal")
    )


def _print_list(folder: Path) -> int:
    library = load_library(folder)
    for reference in library.references:
        print(f"{reference.reference_id}  {reference.label or 'no label'}")
        for item in reference.versions:
            problem = video_problem(item)
            print(_describe_version(item) + (f" ({problem})" if problem else ""))
    problems = find_problems(folder, library)
    if problems:
        print("\nProblems:")
        print("\n".join(f"  {problem}" for problem in problems))
    print(f"\nReferences: {len(library.references)}")
    return 1 if problems else 0


def main(arguments: list[str] | None = None, *, folder: Path = LIBRARY_DIR) -> int:
    args = _parser().parse_args(arguments)
    try:
        if args.command == "list":
            return _print_list(folder)
        if args.command == "remove":
            removed = remove(folder, args.reference_id)
            print(f"Removed {removed.reference_id} and its poses. The videos were not touched.")
            return 0
        reference = _register(args, folder)
        print(f"Saved {reference.reference_id}")
        print(_describe_version(reference.current))
        if reference.current.quality.person_coverage < _LOW_COVERAGE:
            print("Warning: the dancer was not found in part of the video. Comparisons may fail.")
        print("The poses are saved in data/references. The video stays where it is.")
        return 0
    except ValidationError as error:
        print(f"error: check these values:\n{describe(error)}", file=sys.stderr)
    except (ReferenceError, VideoError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
