"""Estimate the poses of a whole video, and save them without losing anything."""

import json
from pathlib import Path
from typing import Final
from zipfile import BadZipFile

import numpy as np

from motion_engine.contracts.landmarks import LANDMARK_NAMES
from motion_engine.contracts.pose import CoordinateSpace, Landmark, PoseFrame, PoseSequence
from motion_engine.pose.base import PoseEstimator
from motion_engine.pose.video import DecodeReport, VideoError, VideoReader

POSE_FILE_VERSION: Final = 1
_DIMENSIONS: Final = {CoordinateSpace.IMAGE_PIXELS: 2, CoordinateSpace.MODEL_WORLD_METERS: 3}


class PoseFileError(Exception):
    """The file does not hold poses that this version can read."""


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


def save_poses(path: Path, sequence: PoseSequence) -> None:
    """Write the estimator's own output, so features can be measured again later.

    The sequence must have at least one frame, all with the same image size and orientation.
    """
    frames = sequence.frames
    if not frames or any(frame.image != frames[0].image for frame in frames):
        raise ValueError("poses can be saved only for frames of one size and orientation")
    names = LANDMARK_NAMES[frames[0].estimator.convention]
    header = {
        "pose_file_version": POSE_FILE_VERSION,
        "schema_version": sequence.schema_version,
        "source_fps": sequence.source_fps,
        "sampling_policy": sequence.sampling_policy,
        "image": frames[0].image.model_dump(mode="json"),
        "estimator": frames[0].estimator.model_dump(mode="json"),
        "landmarks": names,
    }
    arrays = {
        "header": np.array(json.dumps(header)),
        "frame_ids": np.array([frame.frame_id for frame in frames], dtype=np.int64),
        "timestamps_ms": np.array([frame.timestamp_ms for frame in frames]),
        "person_detected": np.array([frame.person_detected for frame in frames]),
    }
    for space, dimensions in _DIMENSIONS.items():
        shape = (len(frames), len(names))
        positions = np.full((*shape, dimensions), np.nan)
        scores = np.full(shape, np.nan)
        listed = np.zeros(shape, dtype=bool)
        """Whether the estimator returned the landmark at all, valid or not."""
        for row, frame in enumerate(frames):
            for name, point in frame.landmarks.get(space, {}).items():
                column = names.index(name)
                listed[row, column] = True
                if point.score is not None:
                    scores[row, column] = point.score
                if point.valid:
                    positions[row, column] = (point.x, point.y, point.z)[:dimensions]
        arrays |= {
            f"{space}_positions": positions,
            f"{space}_scores": scores,
            f"{space}_listed": listed,
        }
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def load_poses(path: Path) -> PoseSequence:
    try:
        # Pickled objects could run code, so they are refused.
        with np.load(path, allow_pickle=False) as file:
            arrays = {name: file[name] for name in file.files}
        header = json.loads(str(arrays["header"]))
        if header["pose_file_version"] != POSE_FILE_VERSION:
            raise PoseFileError(f"{path.name} was saved by another version of the app")
        names = header["landmarks"]
        frames = []
        for row in range(len(arrays["frame_ids"])):
            landmarks: dict[CoordinateSpace, dict[str, Landmark]] = {}
            for space in _DIMENSIONS:
                listed = np.flatnonzero(arrays[f"{space}_listed"][row])
                if not listed.size:
                    continue
                positions = arrays[f"{space}_positions"][row].tolist()
                scores = arrays[f"{space}_scores"][row].tolist()
                points = {}
                for column in listed.tolist():
                    position, score = positions[column], scores[column]
                    valid = all(value == value for value in position)  # NaN differs from itself
                    points[names[column]] = Landmark(
                        **(dict(zip("xyz", position, strict=False)) if valid else {}),
                        score=score if score == score else None,
                        valid=valid,
                    )
                landmarks[space] = points
            frames.append(
                PoseFrame(
                    frame_id=int(arrays["frame_ids"][row]),
                    timestamp_ms=float(arrays["timestamps_ms"][row]),
                    image=header["image"],
                    estimator=header["estimator"],
                    person_detected=bool(arrays["person_detected"][row]),
                    landmarks=landmarks,
                )
            )
        return PoseSequence(
            schema_version=header["schema_version"],
            source_fps=header["source_fps"],
            sampling_policy=header["sampling_policy"],
            frames=tuple(frames),
        )
    except (OSError, EOFError, ValueError, KeyError, IndexError, BadZipFile) as error:
        raise PoseFileError(f"{path.name} is missing or damaged") from error
