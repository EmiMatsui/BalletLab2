"""Measure one estimator on every listed clip. Runs in its own process.

A separate process gives each model a true cold start and its own peak memory.
"""

import resource
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict

from motion_engine.benchmark.clips import Clip, load_manifest
from motion_engine.contracts.landmarks import LANDMARK_NAMES, SHARED_BODY_LANDMARKS
from motion_engine.contracts.pose import CoordinateSpace, EstimatorMetadata, PoseFrame
from motion_engine.pose.base import PoseEstimator
from motion_engine.pose.factory import create_estimator
from motion_engine.pose.video import VideoReader


class ResultModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ClipResult(ResultModel):
    clip_id: str
    frames: int
    damaged_frames: int
    frames_without_person: int
    latencies_ms: tuple[float, ...]
    """Time inside estimate() for each frame, in order. Excludes reading the video."""
    elapsed_ms: float
    """Reading and estimating the whole clip."""
    valid_landmarks: dict[str, int]
    """For each landmark, the number of frames where it had a usable position."""


class RunResult(ResultModel):
    estimator: EstimatorMetadata
    load_ms: float
    """Importing the libraries and loading the model."""
    baseline_memory_mb: float
    peak_memory_mb: float
    clips: tuple[ClipResult, ...]


def peak_memory_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def measure_clip(estimator: PoseEstimator, clip: Clip, folder: Path) -> ClipResult:
    valid = dict.fromkeys(LANDMARK_NAMES[estimator.metadata.convention], 0)
    latencies: list[float] = []
    without_person = 0
    started = perf_counter()
    with VideoReader(folder / clip.file, mirrored=clip.mirrored) as video:
        for frame in video:
            before = perf_counter()
            pose: PoseFrame = estimator.estimate(frame)
            latencies.append((perf_counter() - before) * 1000)
            without_person += not pose.person_detected
            for name, point in pose.landmarks.get(CoordinateSpace.IMAGE_PIXELS, {}).items():
                valid[name] += point.valid
    return ClipResult(
        clip_id=clip.clip_id,
        frames=video.report.decoded,
        damaged_frames=video.report.undecodable + video.report.bad_timestamps,
        frames_without_person=without_person,
        latencies_ms=tuple(latencies),
        elapsed_ms=(perf_counter() - started) * 1000,
        valid_landmarks=valid,
    )


def measure_run(
    create: Callable[[], PoseEstimator], clips: tuple[Clip, ...], folder: Path
) -> RunResult:
    baseline = peak_memory_mb()
    started = perf_counter()
    with create() as estimator:
        load_ms = (perf_counter() - started) * 1000
        results = []
        for index, clip in enumerate(clips):
            if index:
                estimator.reset()
            results.append(measure_clip(estimator, clip, folder))
        return RunResult(
            estimator=estimator.metadata,
            load_ms=load_ms,
            baseline_memory_mb=baseline,
            peak_memory_mb=peak_memory_mb(),
            clips=tuple(results),
        )


def landmark_group(name: str) -> str:
    """Compare only shared body landmarks. The other groups exist to describe each model."""
    if name in SHARED_BODY_LANDMARKS:
        return "shared body"
    if name.endswith(("_toe", "_foot_index")):
        return "toes"
    if name.startswith(("left_", "right_")) and "_eye_" not in name:
        return "hands"
    return "face"


if __name__ == "__main__":
    estimator_name, clips_folder, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    run = measure_run(
        lambda: create_estimator(estimator_name), load_manifest(clips_folder).clips, clips_folder
    )
    output.write_text(run.model_dump_json(), encoding="utf-8")
