"""The private list of clips that may be used for benchmarks.

Clips and the manifest stay in data/clips, which Git ignores. Reports refer to clips by ID only.
From the backend directory: python -m motion_engine.benchmark.clips --help
"""

import argparse
import hashlib
import sys
from datetime import date
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from motion_engine.pose.video import VideoError, VideoReader

CLIPS_DIR: Final = Path(__file__).resolve().parents[3] / "data" / "clips"
MANIFEST_NAME: Final = "manifest.json"
VIDEO_SUFFIXES: Final = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

DANCER_PATTERN: Final = r"^dancer-\d{2}$"
"""A fixed shape, so a real name cannot be entered by mistake."""
SLUG_PATTERN: Final = r"^[a-z0-9]+(-[a-z0-9]+)*$"


class View(StrEnum):
    FRONT = "front"
    BACK = "back"
    SIDE = "side"
    DIAGONAL = "diagonal"
    CHANGING = "changing"
    UNKNOWN = "unknown"


class Trait(StrEnum):
    """Conditions the benchmark should cover."""

    FAST_ROTATION = "fast_rotation"
    SLOW_MOVEMENT = "slow_movement"
    PARTIAL_OCCLUSION = "partial_occlusion"
    FEET_VISIBLE = "feet_visible"


class Source(StrEnum):
    OWN_RECORDING = "own_recording"
    SHARED_WITH_ME = "shared_with_me"
    LICENSED = "licensed"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Permission(_Record):
    """Why this clip may be used. Everyone visible in it must have agreed."""

    source: Source
    confirmed_on: date
    note: str | None = None
    """Who agreed and to what, or the license and where it is published."""

    @model_validator(mode="after")
    def _others_material_needs_a_note(self) -> Self:
        if self.source is not Source.OWN_RECORDING and not (self.note or "").strip():
            raise ValueError(f"a note is required when the source is {self.source}")
        return self


class Measured(_Record):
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


class Clip(_Record):
    clip_id: str = Field(pattern=r"^clip-\d{3,}$")
    file: str
    """Path relative to the clips folder."""
    dancer: str = Field(pattern=DANCER_PATTERN)
    recording_group: str = Field(pattern=SLUG_PATTERN)
    """Clips from one session share a group, so data splits can keep them together."""
    movement_family: str = Field(pattern=SLUG_PATTERN)
    technique: str | None = None
    """None when unknown. This is context from the user, not a verified label."""
    view: View
    mirrored: bool
    traits: tuple[Trait, ...]
    permission: Permission
    measured: Measured

    @model_validator(mode="after")
    def _file_stays_in_the_clips_folder(self) -> Self:
        path = PurePosixPath(self.file)
        if not self.file or path.is_absolute() or ".." in path.parts:
            raise ValueError("file must be a path inside the clips folder")
        return self


class ClipManifest(_Record):
    schema_version: Literal["1"] = "1"
    next_number: int = Field(default=1, ge=1)
    """IDs are never reused, so old reports cannot end up pointing at a different clip."""
    clips: tuple[Clip, ...] = ()

    @model_validator(mode="after")
    def _clips_are_unique(self) -> Self:
        for label, values in (
            ("clip ID", [clip.clip_id for clip in self.clips]),
            ("file", [clip.file for clip in self.clips]),
            ("video content", [clip.measured.sha256 for clip in self.clips]),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"the same {label} is listed twice")
        if any(int(clip.clip_id.removeprefix("clip-")) >= self.next_number for clip in self.clips):
            raise ValueError("next_number must be higher than every clip ID")
        return self

    def digest(self) -> str:
        """Identify the exact clips and descriptions used in an experiment."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class ClipDescription(BaseModel):
    """What the user supplies for a new clip."""

    model_config = ConfigDict(extra="forbid")

    dancer: Annotated[str, Field(pattern=DANCER_PATTERN)]
    recording_group: Annotated[str, Field(pattern=SLUG_PATTERN)]
    movement_family: Annotated[str, Field(pattern=SLUG_PATTERN)]
    technique: str | None = None
    view: View
    mirrored: bool = False
    traits: tuple[Trait, ...] = ()
    permission: Permission


class ManifestError(Exception):
    """The requested change or the stored manifest is not usable."""


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_manifest(folder: Path) -> ClipManifest:
    path = folder / MANIFEST_NAME
    if not path.exists():
        return ClipManifest()
    try:
        return ClipManifest.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise ManifestError(f"{path} is not valid:\n{describe(error)}") from error


def save_manifest(folder: Path, manifest: ClipManifest) -> None:
    partial = folder / f".{MANIFEST_NAME}.partial"
    partial.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    partial.replace(folder / MANIFEST_NAME)


def describe(error: ValidationError) -> str:
    return "\n".join(
        f"  {'.'.join(str(part) for part in item['loc']) or 'manifest'}: {item['msg']}"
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


def add_clip(folder: Path, video: Path, description: ClipDescription) -> Clip:
    """Measure a video that is already in the clips folder and list it."""
    manifest = load_manifest(folder)
    try:
        relative = video.resolve(strict=True).relative_to(folder.resolve()).as_posix()
    except FileNotFoundError as error:
        raise ManifestError(f"{video} does not exist") from error
    except ValueError as error:
        raise ManifestError(f"move the video into {folder} first") from error

    measured = measure(video)
    for existing in manifest.clips:
        if existing.file == relative or existing.measured.sha256 == measured.sha256:
            raise ManifestError(f"this video is already listed as {existing.clip_id}")

    clip = Clip(
        clip_id=f"clip-{manifest.next_number:03d}",
        file=relative,
        measured=measured,
        **{name: getattr(description, name) for name in ClipDescription.model_fields},
    )
    updated = ClipManifest(next_number=manifest.next_number + 1, clips=(*manifest.clips, clip))
    save_manifest(folder, updated)
    return clip


def remove_clip(folder: Path, clip_id: str) -> Clip:
    """Remove a clip from the list. The video file is left alone."""
    manifest = load_manifest(folder)
    removed = next((clip for clip in manifest.clips if clip.clip_id == clip_id), None)
    if removed is None:
        raise ManifestError(f"{clip_id} is not in the manifest")
    remaining = tuple(clip for clip in manifest.clips if clip is not removed)
    save_manifest(folder, ClipManifest(next_number=manifest.next_number, clips=remaining))
    return removed


def find_problems(folder: Path, manifest: ClipManifest) -> list[str]:
    """Differences between the manifest and the files, any of which blocks a benchmark."""
    problems = []
    for clip in manifest.clips:
        path = folder / clip.file
        if not path.is_file():
            problems.append(f"{clip.clip_id}: file is missing")
        elif file_digest(path) != clip.measured.sha256:
            problems.append(f"{clip.clip_id}: file has changed since it was added")
    return problems


def find_unlisted(folder: Path, manifest: ClipManifest) -> list[str]:
    listed = {clip.file for clip in manifest.clips}
    return sorted(
        relative
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_SUFFIXES
        and (relative := path.relative_to(folder).as_posix()) not in listed
    )


def find_gaps(manifest: ClipManifest) -> list[str]:
    """What the plan asks the clips to cover, where possible, that is still absent."""
    present = {trait for clip in manifest.clips for trait in clip.traits}
    gaps = [f"no clip with {trait}" for trait in Trait if trait not in present]
    if len({clip.movement_family for clip in manifest.clips}) < 2:
        gaps.append("fewer than two movement families")
    if len({clip.dancer for clip in manifest.clips}) < 2:
        gaps.append("fewer than two dancers: results would describe one person only")
    return gaps


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage the private list of benchmark clips.")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="measure and list a video already in data/clips")
    add.add_argument("video", type=Path)
    add.add_argument("--dancer", required=True, help="a pseudonym such as dancer-01")
    add.add_argument("--group", required=True, help="the recording session, such as session-01")
    add.add_argument("--family", required=True, help="kind of movement, such as turns or adagio")
    add.add_argument("--technique", help="name of the movement; leave out if unknown")
    add.add_argument("--view", required=True, choices=[view.value for view in View])
    add.add_argument("--mirrored", action="store_true", help="the video is a mirror view")
    add.add_argument(
        "--trait", action="append", default=[], choices=[trait.value for trait in Trait]
    )
    add.add_argument("--source", required=True, choices=[source.value for source in Source])
    add.add_argument("--note", help="who agreed and to what, or the license")
    add.add_argument(
        "--i-have-permission",
        action="store_true",
        required=True,
        help="confirm that everyone visible agreed to this use",
    )

    remove = commands.add_parser("remove", help="unlist a clip without deleting its file")
    remove.add_argument("clip_id")
    commands.add_parser("check", help="verify the files and show what is still missing")
    return parser


def _print_check(folder: Path) -> int:
    manifest = load_manifest(folder)
    for clip in manifest.clips:
        measured = clip.measured
        print(
            f"{clip.clip_id}  {clip.dancer}  {clip.recording_group}  {clip.movement_family}"
            f"  {clip.technique or 'technique unknown'}  {clip.view}"
            f"  {measured.width}x{measured.height}  {measured.duration_ms / 1000:.1f} s"
            f"  {measured.frames} frames"
            + (f"  {measured.damaged_frames} damaged" if measured.damaged_frames else "")
            + ("  ended early" if measured.ended_early else "")
        )
    problems = find_problems(folder, manifest)
    for title, lines in (
        ("Problems", problems),
        ("Videos not listed yet", find_unlisted(folder, manifest)),
        ("Not covered yet", find_gaps(manifest)),
    ):
        if lines:
            print(f"\n{title}:")
            print("\n".join(f"  {line}" for line in lines))
    print(f"\n{len(manifest.clips)} clips. Manifest digest: {manifest.digest()}")
    return 1 if problems else 0


def main(arguments: list[str] | None = None, *, folder: Path = CLIPS_DIR) -> int:
    args = _parser().parse_args(arguments)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if args.command == "add":
            description = ClipDescription(
                dancer=args.dancer,
                recording_group=args.group,
                movement_family=args.family,
                technique=args.technique,
                view=args.view,
                mirrored=args.mirrored,
                traits=tuple(sorted({Trait(value) for value in args.trait})),
                permission=Permission(
                    source=args.source, confirmed_on=date.today(), note=args.note
                ),
            )
            clip = add_clip(folder, args.video, description)
            print(f"Added {clip.clip_id}")
            return 0
        if args.command == "remove":
            clip = remove_clip(folder, args.clip_id)
            print(f"Removed {clip.clip_id} from the list. The file is still at {clip.file}")
            return 0
        return _print_check(folder)
    except ValidationError as error:
        print(f"error: check these values:\n{describe(error)}", file=sys.stderr)
    except (ManifestError, VideoError) as error:
        print(f"error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
