from datetime import date
from pathlib import Path

import pytest

from motion_engine.benchmark import pose as benchmark
from motion_engine.benchmark.clips import (
    Clip,
    ClipDescription,
    add_clip,
    load_manifest,
)
from motion_engine.benchmark.measure import RunResult, landmark_group, measure_run
from motion_engine.benchmark.pose import Experiment, coverage, main, warm_latencies
from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.media import Permission, Source, View
from motion_engine.pose.factory import ESTIMATOR_NAMES
from motion_engine.pose.models import ALL_MODELS
from tests.synthetic_video import damage_middle, write_video
from tests.test_pose_video import FakeEstimator

SECRET = "private-name"


class CountingEstimator(FakeEstimator):
    """Finds one knee in every frame except the first after a reset."""

    resets = 0

    def reset(self) -> None:
        self.resets += 1
        self.seen.clear()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    clips = tmp_path / "clips"
    clips.mkdir()
    for index in (1, 2):
        path = clips / f"{SECRET}-{index}.mp4"
        write_video(path, durations_ms=[40] * (6 + index))
        description = ClipDescription(
            dancer="dancer-01",
            recording_group="session-01",
            movement_family="turns",
            technique=SECRET,
            view=View.FRONT,
            permission=Permission(
                source=Source.OWN_RECORDING, confirmed_on=date(2026, 12, 26), note=SECRET
            ),
        )
        add_clip(clips, path, description)
    return clips


def measured(folder: Path) -> RunResult:
    return measure_run(CountingEstimator, load_manifest(folder).clips, folder)


def test_measurements_match_what_the_estimator_did(folder: Path) -> None:
    run = measured(folder)

    assert [clip.frames for clip in run.clips] == [7, 8]
    assert [len(clip.latencies_ms) for clip in run.clips] == [7, 8]
    assert [clip.frames_without_person for clip in run.clips] == [1, 1], "reset between clips"
    assert [clip.valid_landmarks["left_knee"] for clip in run.clips] == [6, 7]
    assert len(warm_latencies(run)) == 14, "only the first frame after loading is cold"
    assert run.peak_memory_mb >= run.baseline_memory_mb > 0


def test_coverage_counts_frames_without_a_person(folder: Path) -> None:
    run = measured(folder)
    assert coverage(run, "shared body") == pytest.approx(100 * 13 / (19 * 15))
    assert coverage(run, "shared body", "clip-001") == pytest.approx(100 * 6 / (19 * 7))
    assert coverage(run, "toes") == 0


def test_landmark_groups() -> None:
    def names(convention: LandmarkConvention, group: str) -> int:
        return sum(landmark_group(name) == group for name in LANDMARK_NAMES[convention])

    mediapipe, coco = LandmarkConvention.MEDIAPIPE_POSE_33, LandmarkConvention.COCO_WHOLEBODY_133
    groups = ("shared body", "toes", "hands", "face")
    assert [names(mediapipe, group) for group in groups] == [19, 2, 6, 6]
    assert [names(coco, group) for group in groups] == [19, 4, 42, 68]


def test_report_is_private_saved_and_alternates_the_order(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []

    def fake_worker(name: str, clips: Path) -> RunResult:
        order.append(name)
        return measured(clips)

    monkeypatch.setattr(benchmark, "run_worker", fake_worker)
    results = tmp_path / "results"
    assert main(["--rounds", "2"], folder=folder, results=results) == 0

    assert order == [*ESTIMATOR_NAMES, *reversed(ESTIMATOR_NAMES)]
    (run_folder,) = results.iterdir()
    raw = (run_folder / "results.json").read_text()
    report = (run_folder / "report.md").read_text()
    experiment = Experiment.model_validate_json(raw)
    assert experiment.manifest_digest == load_manifest(folder).digest()
    assert SECRET not in raw + report
    assert "clip-002" in report
    assert "does not measure accuracy" in report


def test_one_failed_model_is_reported_and_keeps_the_other(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_worker(name: str, clips: Path) -> RunResult:
        if name == "rtmw":
            raise RuntimeError("exit code -9: no error message")
        return measured(clips)

    monkeypatch.setattr(benchmark, "run_worker", fake_worker)
    assert main(["--rounds", "1"], folder=folder, results=tmp_path / "results") == 1
    (report,) = (tmp_path / "results").glob("*/report.md")
    assert "rtmw, round 1: exit code -9" in report.read_text()
    assert "| mediapipe |" in report.read_text()


def test_nothing_runs_without_verified_clips(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(name: str, clips: Path) -> RunResult:
        raise AssertionError("the benchmark should not have started")

    monkeypatch.setattr(benchmark, "run_worker", unexpected)
    results = tmp_path / "results"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main([], folder=empty, results=results) == 1

    first: Clip = load_manifest(folder).clips[0]
    damage_middle(folder / first.file)
    assert main([], folder=folder, results=results) == 1
    assert not results.exists()


def test_real_models_run_in_their_own_processes(folder: Path, tmp_path: Path) -> None:
    if any(not model.path.is_file() for model in ALL_MODELS):
        pytest.skip("models not downloaded")
    assert main(["--rounds", "1"], folder=folder, results=tmp_path / "results") == 0
    (raw,) = (tmp_path / "results").glob("*/results.json")
    experiment = Experiment.model_validate_json(raw.read_bytes())
    assert [run.estimator.convention for runs in experiment.results.values() for run in runs] == [
        LandmarkConvention.MEDIAPIPE_POSE_33,
        LandmarkConvention.COCO_WHOLEBODY_133,
        LandmarkConvention.COCO_WHOLEBODY_133,
    ]
