import json
from pathlib import Path

import numpy as np
import pytest

import motion_engine.references.__main__ as command
from motion_engine.contracts.pose import Landmark, PoseFrame, PoseSequence
from motion_engine.pose.base import VideoFrame
from motion_engine.pose.sequence import PoseFileError, load_poses, save_poses
from motion_engine.references.library import (
    LIBRARY_NAME,
    ReferenceError,
    find_problems,
    load_library,
    load_reference,
)
from motion_engine.summary.metrics import summarize_motion
from tests.synthetic_motion import MOTIONS, pose_sequence
from tests.synthetic_video import write_video
from tests.test_pose_video import FakeEstimator, make_pose

# Pose files


@pytest.mark.parametrize("name", ["unregistered", "partly-hidden"])
def test_poses_survive_saving_exactly(tmp_path: Path, name: str) -> None:
    original = pose_sequence(MOTIONS[name], jitter_pixels=1)
    save_poses(tmp_path / "a.npz", original)
    assert load_poses(tmp_path / "a.npz") == original


def test_invalid_points_and_scores_survive_saving(tmp_path: Path) -> None:
    points = {
        "nose": Landmark(x=1.1, y=2.2, score=0.9, valid=True),
        "left_knee": Landmark(score=0.1, valid=False),
        "right_knee": Landmark(valid=False),
    }
    original = PoseSequence(sampling_policy="every_frame", frames=(make_pose(points),))
    save_poses(tmp_path / "a.npz", original)
    assert load_poses(tmp_path / "a.npz") == original


def test_unreadable_pose_files_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "a.npz"
    with pytest.raises(PoseFileError):
        load_poses(path)
    save_poses(path, pose_sequence(MOTIONS["travel"]))
    path.write_bytes(path.read_bytes()[:500])
    with pytest.raises(PoseFileError):
        load_poses(path)
    np.savez(path, header=np.array([{"code": print}], dtype=object))
    with pytest.raises(PoseFileError):
        load_poses(path)


# The library


class NobodyEstimator(FakeEstimator):
    def estimate(self, frame: VideoFrame) -> PoseFrame:
        return make_pose({}, frame, person=False)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(command, "create_estimator", lambda name: FakeEstimator())
    write_video(tmp_path / "first.mp4", durations_ms=[40] * 6)
    write_video(tmp_path / "second.mp4", durations_ms=[40] * 9)
    return tmp_path / "references"


def run(folder: Path, *arguments: str, video: str = "first.mp4", **changes: str | None) -> int:
    options = {"view": "front", "source": "own_recording"} | changes
    line = [*arguments, str(folder.parent / video), "--i-have-permission"]
    for option, value in options.items():
        if value is not None:
            line += [f"--{option.replace('_', '-')}", value]
    return command.main(line, folder=folder)


def test_a_reference_needs_no_label(folder: Path) -> None:
    assert run(folder, "add") == 0
    (reference,) = load_library(folder).references
    item = reference.current
    assert (reference.reference_id, reference.label, item.version) == ("ref-001", None, 1)
    assert item.expert_approval is None and item.camera.moving is None
    assert item.measured.frames == 6
    assert item.quality.person_coverage == pytest.approx(5 / 6)
    assert item.analysis.estimator == FakeEstimator.metadata
    assert item.video == (folder.parent / "first.mp4").resolve()


def test_context_and_approval_are_kept(folder: Path) -> None:
    assert (
        run(folder, "add", label=" Slow turn ", camera="fixed", expert_approved_by="my teacher")
        == 0
    )
    (reference,) = load_library(folder).references
    assert reference.label == "Slow turn"
    assert reference.current.camera.moving is False
    approval = reference.current.expert_approval
    assert approval is not None and approval.approved_by == "my teacher"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source": "licensed"}, "note is required"),
        ({"label": "  "}, "label"),
        ({"expert_approved_by": ""}, "approved_by"),
        ({"video": "missing.mp4"}, "missing.mp4"),
    ],
)
def test_bad_input_stores_nothing(
    folder: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, str], message: str
) -> None:
    video = changes.pop("video", "first.mp4")
    assert run(folder, "add", video=video, **changes) == 1
    assert message in capsys.readouterr().err
    assert not folder.exists() or not list(folder.iterdir())


def test_permission_must_be_confirmed(folder: Path) -> None:
    line = ["add", str(folder.parent / "first.mp4"), "--view", "front", "--source", "licensed"]
    with pytest.raises(SystemExit):
        command.main(line, folder=folder)


def test_a_video_without_a_dancer_is_refused(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(command, "create_estimator", lambda name: NobodyEstimator())
    assert run(folder, "add") == 1
    assert "no dancer" in capsys.readouterr().err
    assert load_library(folder).references == ()


def test_versions_are_added_and_old_ones_stay(folder: Path) -> None:
    assert run(folder, "add", label="Turn") == 0
    first = load_library(folder).get("ref-001").current
    assert run(folder, "update", "ref-001", video="second.mp4", view="side") == 0

    reference = load_library(folder).get("ref-001")
    assert reference.label == "Turn"
    assert reference.versions[0] == first
    assert (reference.current.version, reference.current.camera.view) == (2, "side")
    assert len(load_reference(folder, "ref-001")[1].frames) == 9
    assert len(load_reference(folder, "ref-001", 1)[1].frames) == 6
    with pytest.raises(ReferenceError, match="no version 3"):
        load_reference(folder, "ref-001", 3)


def test_the_same_recording_is_not_stored_twice(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(folder, "add") == 0
    assert run(folder, "add") == 1
    assert run(folder, "update", "ref-001") == 1
    assert "already ref-001 version 1" in capsys.readouterr().err
    assert run(folder, "update", "ref-009", video="second.mp4") == 1
    assert len(list(folder.glob("*.npz"))) == 1


def test_removing_deletes_poses_but_not_videos_or_ids(folder: Path) -> None:
    assert run(folder, "add") == 0
    assert run(folder, "update", "ref-001", video="second.mp4") == 0
    assert command.main(["remove", "ref-001"], folder=folder) == 0
    assert [path.name for path in folder.iterdir()] == [LIBRARY_NAME]
    assert (folder.parent / "first.mp4").exists() and (folder.parent / "second.mp4").exists()
    assert run(folder, "add") == 0
    assert load_library(folder).references[0].reference_id == "ref-002"
    assert command.main(["remove", "ref-001"], folder=folder) == 1


def test_comparing_works_without_the_video(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(folder, "add") == 0
    (folder.parent / "first.mp4").unlink()
    _, sequence = load_reference(folder, "ref-001")
    assert summarize_motion(sequence).quality.frames == 6
    assert command.main(["list"], folder=folder) == 0
    assert "video has moved or was deleted" in capsys.readouterr().out


def test_changed_poses_are_never_used(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(folder, "add") == 0
    save_poses(folder / "ref-001-v1.npz", pose_sequence(MOTIONS["travel"]))
    (folder / "ref-007-v1.npz").write_bytes(b"")
    with pytest.raises(ReferenceError, match="has changed"):
        load_reference(folder, "ref-001")
    assert find_problems(folder, load_library(folder)) == [
        "ref-001-v1.npz is missing or has changed",
        "ref-007-v1.npz is not in the list",
    ]
    assert command.main(["list"], folder=folder) == 1


def test_a_damaged_library_is_reported_and_kept(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(folder, "add") == 0
    path = folder / LIBRARY_NAME
    content = json.loads(path.read_text())
    content["next_number"] = 1
    path.write_text(json.dumps(content))
    before = path.read_bytes()
    assert run(folder, "add", video="second.mp4") == 1
    assert "next_number" in capsys.readouterr().err
    assert path.read_bytes() == before
