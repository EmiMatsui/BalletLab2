from pathlib import Path
from typing import Self

import numpy as np
import pytest

from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.contracts.pose import (
    CoordinateSpace,
    EstimatorMetadata,
    ImageInfo,
    Landmark,
    PoseFrame,
)
from motion_engine.pose.base import VideoFrame
from motion_engine.pose.overlay import (
    LEFT_COLOR,
    SKELETON_EDGES,
    draw_pose,
    missing_body_landmarks,
)
from motion_engine.pose.preview import main, preview_size, write_preview
from motion_engine.pose.video import VideoError, VideoReader
from tests.synthetic_video import damage_middle, write_video

EVEN = [40] * 8
UNEVEN = [40, 40, 120, 20, 40, 200, 40, 40]
METADATA = EstimatorMetadata(
    name="fake",
    version="1",
    model="synthetic",
    convention=LandmarkConvention.MEDIAPIPE_POSE_33,
    execution_provider="cpu",
)


def make_pose(
    points: dict[str, Landmark], frame: VideoFrame | None = None, *, person: bool = True
) -> PoseFrame:
    return PoseFrame(
        frame_id=frame.frame_id if frame else 0,
        timestamp_ms=frame.timestamp_ms if frame else 0,
        image=frame.info if frame else ImageInfo(width=200, height=200),
        estimator=METADATA,
        person_detected=person,
        landmarks={CoordinateSpace.IMAGE_PIXELS: points} if person else {},
    )


class FakeEstimator:
    """Finds a knee in every frame except the first."""

    metadata = METADATA

    def __init__(self) -> None:
        self.seen: list[VideoFrame] = []

    def estimate(self, frame: VideoFrame) -> PoseFrame:
        self.seen.append(frame)
        knee = Landmark(x=5, y=5, valid=True)
        return make_pose({"left_knee": knee}, frame, person=len(self.seen) > 1)

    def reset(self) -> None: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None: ...


# Reading


@pytest.mark.parametrize("durations", [EVEN, UNEVEN])
def test_timestamps_come_from_the_file(tmp_path: Path, durations: list[int]) -> None:
    with VideoReader(write_video(tmp_path / "a.mp4", durations_ms=durations)) as video:
        frames = list(video)

    expected = [sum(durations[:index]) for index in range(len(durations))]
    assert [frame.timestamp_ms for frame in frames] == pytest.approx(expected, abs=0.5)
    assert [frame.frame_id for frame in frames] == list(range(len(durations)))
    assert video.report.decoded == len(durations)
    assert not video.report.ended_early


@pytest.mark.parametrize(
    ("rotation", "size", "red_corner"),
    [
        (0, (64, 48), (0, 0)),
        (90, (48, 64), (0, 1)),
        (180, (64, 48), (1, 1)),
        (270, (48, 64), (1, 0)),
    ],
)
def test_rotated_video_becomes_upright_rgb(
    tmp_path: Path, rotation: int, size: tuple[int, int], red_corner: tuple[int, int]
) -> None:
    path = write_video(tmp_path / "a.mp4", durations_ms=EVEN, rotation=rotation)
    with VideoReader(path, mirrored=True) as video:
        frame = next(iter(video))

    info = frame.info
    assert (info.width, info.height) == size
    assert info.rotation_applied_degrees == rotation
    assert info.mirrored
    row = info.height * (1 + 2 * red_corner[0]) // 4
    column = info.width * (1 + 2 * red_corner[1]) // 4
    red, _, blue = frame.rgb[row, column]
    assert red > 180 and blue < 90


def test_reading_continues_after_a_damaged_frame(tmp_path: Path) -> None:
    path = write_video(tmp_path / "a.mp4", durations_ms=EVEN)
    damage_middle(path)
    with VideoReader(path) as video:
        frames = list(video)

    assert video.report.undecodable == 1
    assert video.report.decoded == len(frames) == 7
    assert not video.report.ended_early
    ids = [frame.frame_id for frame in frames]
    assert len(set(range(8)) - set(ids)) == 1 and ids[-1] == 7, "one gap, before the last frame"
    # Later frames keep their true times instead of closing the gap.
    assert [frame.timestamp_ms for frame in frames] == pytest.approx([i * 40 for i in ids], abs=0.5)


def test_unreadable_files_are_reported(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    with pytest.raises(VideoError, match="junk.mp4"):
        VideoReader(junk)
    with pytest.raises(FileNotFoundError):
        VideoReader(tmp_path / "missing.mp4")


def test_reader_cannot_be_silently_reused(tmp_path: Path) -> None:
    with VideoReader(write_video(tmp_path / "a.mp4", durations_ms=EVEN)) as video:
        list(video)
        with pytest.raises(RuntimeError, match="once"):
            iter(video)


# Drawing


@pytest.mark.parametrize("convention", list(LandmarkConvention))
def test_skeleton_uses_known_landmarks(convention: LandmarkConvention) -> None:
    names = {name for edge in SKELETON_EDGES[convention] for name in edge}
    assert names <= set(LANDMARK_NAMES[convention])


def test_limb_is_drawn_only_when_both_ends_are_valid() -> None:
    blank = np.zeros((200, 200, 3), np.uint8)
    hip, knee = Landmark(x=50, y=80, valid=True), Landmark(x=50, y=180, valid=True)

    whole = draw_pose(blank, make_pose({"left_hip": hip, "left_knee": knee}))
    broken = draw_pose(blank, make_pose({"left_hip": hip, "left_knee": Landmark(valid=False)}))

    # Smoothed edges blend slightly with the background.
    assert tuple(whole[130, 50]) == pytest.approx(LEFT_COLOR, abs=40)
    assert tuple(broken[130, 50]) == (0, 0, 0)
    assert tuple(broken[80, 50]) == LEFT_COLOR
    assert not broken[:4, :4].any(), "a missing point must not be drawn at the origin"
    assert not blank.any(), "the source image must not change"


def test_pose_is_scaled_to_a_resized_image() -> None:
    pose = make_pose({"left_knee": Landmark(x=100, y=60, valid=True)})
    assert tuple(draw_pose(np.zeros((100, 100, 3), np.uint8), pose)[30, 50]) == LEFT_COLOR


def test_missing_body_landmarks() -> None:
    pose = make_pose({"left_knee": Landmark(x=1, y=1, valid=True), "nose": Landmark(valid=False)})
    missing = missing_body_landmarks(pose)
    assert "nose" in missing and "left_knee" not in missing


# Preview


def test_preview_size() -> None:
    assert preview_size(3840, 2160) == (1280, 720)
    assert preview_size(1080, 1920) == (720, 1280)
    assert preview_size(65, 49) == (64, 48)


def test_preview_keeps_the_playback_speed_of_uneven_video(tmp_path: Path) -> None:
    source = write_video(tmp_path / "a.mp4", durations_ms=UNEVEN, size=(320, 240))
    output = tmp_path / "out" / "preview.mp4"
    estimator = FakeEstimator()

    summary = write_preview(source, output, estimator)

    assert len(estimator.seen) == summary.decode.decoded == 8
    assert (summary.without_person, summary.with_missing_points) == (1, 7)
    assert list(output.parent.iterdir()) == [output], "no partial file is left behind"
    with VideoReader(output) as preview:
        last = list(preview)[-1]
    # The last source frame starts at 500 ms. Allow one preview frame of rounding.
    assert last.timestamp_ms == pytest.approx(500, abs=1000 / 14.8)


def test_failed_preview_leaves_nothing_behind(tmp_path: Path) -> None:
    class Broken(FakeEstimator):
        def estimate(self, frame: VideoFrame) -> PoseFrame:
            raise RuntimeError("model failed")

    source = write_video(tmp_path / "a.mp4", durations_ms=EVEN, size=(320, 240))
    with pytest.raises(RuntimeError, match="model failed"):
        write_preview(source, tmp_path / "out" / "preview.mp4", Broken())
    assert list((tmp_path / "out").iterdir()) == []


def test_command_protects_existing_files(tmp_path: Path) -> None:
    source = write_video(tmp_path / "a.mp4", durations_ms=EVEN)
    before = source.read_bytes()
    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"keep")

    for output in (source, existing):
        with pytest.raises(SystemExit):
            main([str(source), "--output", str(output)])
    with pytest.raises(SystemExit):
        main([str(source), "--output", str(source), "--overwrite"])
    assert source.read_bytes() == before
    assert existing.read_bytes() == b"keep"
