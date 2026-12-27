"""Performances that others can be compared with.

A reference is something to compare with, not a definition of correct technique. It is also not an
example for recognizing movements: those will be a separate collection that needs its own choice.

The library stays in data/references, which Git ignores. It holds the measured poses and a link to
the video, never a copy of the video.
"""

from datetime import date
from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import Field, StringConstraints, ValidationError, model_validator

from motion_engine.contracts.features import FEATURE_VERSION
from motion_engine.contracts.metrics import RecordingQuality
from motion_engine.contracts.pose import EstimatorMetadata, PoseSequence
from motion_engine.contracts.segments import SEGMENTATION_VERSION
from motion_engine.media import Measured, Permission, Record, View, describe, file_digest, measure
from motion_engine.pose.base import PoseEstimator
from motion_engine.pose.sequence import PoseFileError, load_poses, read_poses, save_poses
from motion_engine.preprocessing.normalize import NORMALIZATION_VERSION
from motion_engine.summary.metrics import recording_quality

LIBRARY_DIR: Final = Path(__file__).resolve().parents[3] / "data" / "references"
LIBRARY_NAME: Final = "library.json"

Text = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\n\r]+$"),
]


class ReferenceError(Exception):
    """The requested change or the stored library is not usable."""


class CameraContext(Record):
    """How it was filmed. Only similar views can be compared."""

    view: View
    mirrored: bool = False
    moving: bool | None = None
    """Whether the camera moved or zoomed. None when unknown. Travel needs a camera that did not."""


class ExpertApproval(Record):
    """Someone qualified agreed that this performance is a good example."""

    approved_by: Text
    """A role such as "my teacher" is enough. A full name is not needed."""
    recorded_on: date


class AnalysisConfig(Record):
    """What produced the stored poses, and the measurement versions at that time.

    Features are always measured again from the poses, so both sides of a comparison use the
    current versions.
    """

    estimator: EstimatorMetadata
    sampling_policy: str
    normalization_version: str = NORMALIZATION_VERSION
    feature_version: str = FEATURE_VERSION
    segmentation_version: str = SEGMENTATION_VERSION


class ReferenceDescription(Record):
    """What the user supplies about one recording."""

    camera: CameraContext
    permission: Permission
    expert_approval: ExpertApproval | None = None
    """None means a personal comparison, such as an earlier attempt."""


class ReferenceVersion(ReferenceDescription):
    """One recording. Never changed after it is stored."""

    version: int = Field(ge=1)
    added_on: date
    video: Path
    """Where the video was. It may have moved since."""
    measured: Measured
    quality: RecordingQuality
    analysis: AnalysisConfig
    poses_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Reference(Record):
    reference_id: str = Field(pattern=r"^ref-\d{3,}$")
    label: Text | None = None
    """What the user calls it. It was not recognized or checked by the app."""
    versions: tuple[ReferenceVersion, ...] = Field(min_length=1)
    """Oldest first."""

    @model_validator(mode="after")
    def _versions_are_numbered(self) -> Self:
        if [item.version for item in self.versions] != list(range(1, len(self.versions) + 1)):
            raise ValueError("versions must be numbered from 1 without gaps")
        return self

    @property
    def current(self) -> ReferenceVersion:
        return self.versions[-1]

    def get(self, version: int | None = None) -> ReferenceVersion:
        if version is None:
            return self.current
        if not 1 <= version <= len(self.versions):
            raise ReferenceError(f"{self.reference_id} has no version {version}")
        return self.versions[version - 1]


class ReferenceLibrary(Record):
    schema_version: Literal["1"] = "1"
    next_number: int = Field(default=1, ge=1)
    """IDs are never reused, so an old comparison cannot point at a different reference."""
    references: tuple[Reference, ...] = ()

    @model_validator(mode="after")
    def _ids_are_unique(self) -> Self:
        ids = [reference.reference_id for reference in self.references]
        if len(set(ids)) != len(ids):
            raise ValueError("the same reference ID is listed twice")
        if any(int(item.removeprefix("ref-")) >= self.next_number for item in ids):
            raise ValueError("next_number must be higher than every reference ID")
        return self

    def get(self, reference_id: str) -> Reference:
        for reference in self.references:
            if reference.reference_id == reference_id:
                return reference
        raise ReferenceError(f"there is no reference {reference_id}")


def load_library(folder: Path) -> ReferenceLibrary:
    path = folder / LIBRARY_NAME
    if not path.exists():
        return ReferenceLibrary()
    try:
        return ReferenceLibrary.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise ReferenceError(f"{path} is not valid:\n{describe(error)}") from error


def _save_library(folder: Path, library: ReferenceLibrary) -> None:
    partial = folder / f".{LIBRARY_NAME}.partial"
    partial.write_text(library.model_dump_json(indent=2) + "\n", encoding="utf-8")
    partial.replace(folder / LIBRARY_NAME)


def poses_path(folder: Path, reference_id: str, version: int) -> Path:
    return folder / f"{reference_id}-v{version}.npz"


def register(
    folder: Path,
    video: Path,
    description: ReferenceDescription,
    estimator: PoseEstimator,
    *,
    label: str | None = None,
    reference_id: str | None = None,
) -> Reference:
    """Add a new reference, or a new version of `reference_id`.

    The label belongs to the reference, so a new version keeps it unless another is given.
    """
    if reference_id is not None:
        load_library(folder).get(reference_id)  # Fail before the slow part.
    measured = measure(video)
    _refuse_duplicate(load_library(folder), measured, estimator.metadata)

    sequence, _ = read_poses(video, estimator, mirrored=description.camera.mirrored)
    quality = recording_quality(sequence)
    if not quality.person_coverage:
        raise ReferenceError("no dancer was found in this video, so there is nothing to compare")

    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / ".poses.partial.npz"
    try:
        save_poses(partial, sequence)
        # Read it again here, because estimating the poses can take minutes.
        library = load_library(folder)
        _refuse_duplicate(library, measured, estimator.metadata)
        existing = None if reference_id is None else library.get(reference_id)
        version = ReferenceVersion(
            **{name: getattr(description, name) for name in ReferenceDescription.model_fields},
            version=len(existing.versions) + 1 if existing else 1,
            added_on=date.today(),
            video=video.resolve(),
            measured=measured,
            quality=quality,
            analysis=AnalysisConfig(
                estimator=estimator.metadata, sampling_policy=sequence.sampling_policy
            ),
            poses_sha256=file_digest(partial),
        )
        if existing:
            updated = Reference(
                reference_id=existing.reference_id,
                label=label if label is not None else existing.label,
                versions=(*existing.versions, version),
            )
            others = tuple(updated if r is existing else r for r in library.references)
            library = ReferenceLibrary(next_number=library.next_number, references=others)
        else:
            updated = Reference(
                reference_id=f"ref-{library.next_number:03d}", label=label, versions=(version,)
            )
            library = ReferenceLibrary(
                next_number=library.next_number + 1, references=(*library.references, updated)
            )
        # The list is written last, so it never names poses that do not exist.
        partial.replace(poses_path(folder, updated.reference_id, version.version))
        _save_library(folder, library)
    finally:
        partial.unlink(missing_ok=True)
    return updated


def _refuse_duplicate(
    library: ReferenceLibrary, measured: Measured, estimator: EstimatorMetadata
) -> None:
    for reference in library.references:
        for item in reference.versions:
            if (item.measured.sha256, item.analysis.estimator) == (measured.sha256, estimator):
                raise ReferenceError(
                    f"this video is already {reference.reference_id} version {item.version} "
                    "with the same pose model"
                )


def load_reference(
    folder: Path, reference_id: str, version: int | None = None
) -> tuple[ReferenceVersion, PoseSequence]:
    """The newest version unless another is asked for. Works without the video."""
    item = load_library(folder).get(reference_id).get(version)
    path = poses_path(folder, reference_id, item.version)
    if not path.is_file() or file_digest(path) != item.poses_sha256:
        raise ReferenceError(f"{path.name} is missing or has changed")
    try:
        return item, load_poses(path)
    except PoseFileError as error:
        raise ReferenceError(str(error)) from error


def remove(folder: Path, reference_id: str) -> Reference:
    """Delete a reference and the poses of all its versions. The videos are left alone."""
    library = load_library(folder)
    removed = library.get(reference_id)
    remaining = tuple(r for r in library.references if r is not removed)
    _save_library(folder, ReferenceLibrary(next_number=library.next_number, references=remaining))
    for item in removed.versions:
        poses_path(folder, reference_id, item.version).unlink(missing_ok=True)
    return removed


def video_problem(item: ReferenceVersion) -> str | None:
    """Why the video cannot be played next to a comparison. The comparison still works."""
    if not item.video.is_file():
        return "video has moved or was deleted"
    if file_digest(item.video) != item.measured.sha256:
        return "video has changed"
    return None


def find_problems(folder: Path, library: ReferenceLibrary) -> list[str]:
    """Poses that are missing, changed or not in the list."""
    problems, known = [], set()
    for reference in library.references:
        for item in reference.versions:
            path = poses_path(folder, reference.reference_id, item.version)
            known.add(path.name)
            if not path.is_file() or file_digest(path) != item.poses_sha256:
                problems.append(f"{path.name} is missing or has changed")
    unlisted = sorted(path.name for path in folder.glob("*.npz") if path.name not in known)
    return problems + [f"{name} is not in the list" for name in unlisted]
