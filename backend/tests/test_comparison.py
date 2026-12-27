import copy
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import motion_engine.comparison.__main__ as command
from motion_engine.comparison.compare import MEASUREMENTS, Recording, compare
from motion_engine.contracts.comparison import (
    Caution,
    ComparisonResult,
    MeasurementDifference,
    PhaseMatch,
    PhasePair,
    Refusal,
)
from motion_engine.contracts.landmarks import mirror_name
from motion_engine.contracts.pose import PoseFrame, PoseSequence
from motion_engine.contracts.segments import Primitive
from motion_engine.media import Permission, Source, View
from motion_engine.pose.base import VideoFrame
from motion_engine.references.library import CameraContext, ReferenceDescription, register
from tests.synthetic_motion import MOTIONS, Motion, pose_sequence
from tests.synthetic_video import write_video
from tests.test_pose_video import FakeEstimator


def changed(name: str, *, speed: float = 1, wait: float = 0, **channels: Any) -> Motion:
    """A shared motion performed at another speed, after a wait, or with other movements."""
    motion = copy.deepcopy(MOTIONS[name])
    motion["channels"] |= channels
    motion["seconds"] = motion["seconds"] / speed + wait
    motion["channels"] = {
        key: [[t / speed + wait, value] for t, value in points]
        for key, points in motion["channels"].items()
    }
    return motion


def recording(motion: Motion, view: View = View.FRONT, **options: Any) -> Recording:
    return Recording(pose_sequence(motion, **options), view)


def result_of(reference: Recording, attempt: Recording, **options: Any) -> ComparisonResult:
    comparison = compare(reference, attempt, **options)
    assert comparison.refusals == () and comparison.result is not None
    return comparison.result


def difference(result: ComparisonResult, metric: str) -> MeasurementDifference:
    return next(item for item in result.differences if item.metric == metric)


def phases(result: ComparisonResult, track: str) -> list[PhasePair]:
    return [pair for pair in result.phases if pair.track == track]


NAMES = [name for name in MOTIONS if name != "partly-hidden"]

# Similarity, timing and duration are separate


@pytest.mark.parametrize("name", NAMES)
def test_the_same_movement_at_another_frame_rate(name: str) -> None:
    result = result_of(
        recording(MOTIONS[name], fps=30), recording(MOTIONS[name], fps=50, jitter_pixels=0.5)
    )
    assert all(d.typical is not None and d.typical < 1.5 for d in result.differences)
    assert result.timing.duration_ratio == pytest.approx(1, abs=0.06)
    if name in ("travel", "turn-around"):  # No matched angle moves, so there is nothing to time.
        assert result.timing.typical_offset_ms is None
    else:
        assert result.timing.typical_offset_ms is not None
        assert result.timing.typical_offset_ms < 60
    assert result.cautions == ()


@pytest.mark.parametrize("name", ["bend-and-stretch", "one-leg-rises", "unregistered"])
def test_slower_changes_the_time_but_not_the_similarity(name: str) -> None:
    result = result_of(recording(MOTIONS[name]), recording(changed(name, speed=2 / 3)))
    assert result.distance < 1
    assert result.timing.duration_ratio == pytest.approx(1.5, abs=0.08)
    assert result.timing.typical_offset_ms is not None
    assert result.timing.typical_offset_ms < 100
    matched = [
        pair
        for pair in result.phases
        if pair.match is PhaseMatch.MATCHED and pair.label is not Primitive.HOLD
    ]
    assert matched
    for pair in matched:
        assert pair.reference and pair.attempt and pair.duration_difference_ms is not None
        # The gentle start and end of a slower movement are missed, so it can look 15% shorter
        # and the holds next to it longer.
        ratio = pair.attempt.duration_ms / pair.reference.duration_ms
        assert 1.5 * 0.85 <= ratio <= 1.5 * 1.05


def test_a_lower_leg_changes_the_similarity_but_not_the_time() -> None:
    lower = changed("one-leg-rises", left_leg=[[1, 0], [2, 50], [4, 50], [5, 0]])
    result = result_of(recording(MOTIONS["one-leg-rises"]), recording(lower))
    leg = difference(result, "left_leg_elevation")
    assert leg.largest == pytest.approx(-30, abs=1)
    assert leg.largest_reference_ms is not None and leg.largest_attempt_ms is not None
    assert 1700 <= leg.largest_reference_ms <= 4300
    assert 1700 <= leg.largest_attempt_ms <= 4300
    assert difference(result, "right_leg_elevation").largest == pytest.approx(0, abs=0.1)
    assert result.timing.duration_ratio == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("name", ["one-leg-rises", "bend-and-stretch", "unregistered"])
def test_a_smaller_movement_is_not_a_timing_difference(name: str) -> None:
    """Matching on the angles themselves put moments up to a second apart here."""
    smaller: dict[str, Any] = {
        channel: [[t, points[0][1] + 0.6 * (value - points[0][1])] for t, value in points]
        for channel, points in MOTIONS[name]["channels"].items()
        if channel != "hips_x"
    }
    result = result_of(
        recording(MOTIONS[name], jitter_pixels=1),
        recording(changed(name, **smaller), jitter_pixels=1, seed=1),
    )
    assert result.timing.typical_offset_ms is not None
    assert result.timing.largest_offset_ms is not None
    assert result.timing.typical_offset_ms < 100
    assert abs(result.timing.largest_offset_ms) < 350
    assert result.cautions == ()


def test_a_late_movement_is_a_timing_difference() -> None:
    """The arm frames the recording, and the leg between its movements comes 0.6 s later."""
    arm = [[1, 0], [2, 90], [8, 90], [9, 0]]
    motion = {"seconds": 10, "channels": {"right_arm": arm, "left_leg": [[4, 0], [5, 60]]}}
    late = {"seconds": 10, "channels": {"right_arm": arm, "left_leg": [[4.6, 0], [5.6, 60]]}}
    result = result_of(recording(motion), recording(late))
    assert result.distance < 1
    assert result.timing.duration_ratio == pytest.approx(1, abs=0.02)
    assert result.timing.largest_offset_ms == pytest.approx(600, abs=80)
    assert result.timing.largest_reference_ms == pytest.approx(4500, abs=600)
    raising = next(p for p in phases(result, "left_leg_elevation") if p.label is Primitive.RAISING)
    assert raising.match is PhaseMatch.MATCHED
    assert raising.duration_difference_ms == pytest.approx(0, abs=100)
    early = result_of(recording(late), recording(motion))
    assert early.timing.largest_offset_ms == pytest.approx(-600, abs=80)


# Original times


def test_waiting_first_is_trimmed_and_original_times_are_kept() -> None:
    name = "one-leg-rises"
    result = result_of(recording(MOTIONS[name]), recording(changed(name, wait=3)))
    assert result.distance < 0.5
    assert result.reference.start_ms == pytest.approx(900, abs=150)
    assert result.attempt.start_ms == pytest.approx(3900, abs=150)
    reference, attempt = result.matched_ms.T
    assert (np.diff(reference) >= 0).all() and (np.diff(attempt) >= 0).all()
    rising = (reference > 1300) & (reference < 1700)
    assert (attempt - reference)[rising] == pytest.approx(3000, abs=80)

    whole = result_of(recording(MOTIONS[name]), recording(changed(name, wait=3)), trim=False)
    assert (whole.attempt.start_ms, whole.attempt.end_ms) == pytest.approx((0, 9000))
    assert whole.distance > result.distance


def test_holding_still_can_be_compared() -> None:
    still = {"seconds": 3, "channels": {"left_leg": [[0, 60]]}}
    lower = {"seconds": 3, "channels": {"left_leg": [[0, 45]]}}
    result = result_of(recording(still), recording(lower))
    assert difference(result, "left_leg_elevation").typical == pytest.approx(15)
    assert result.timing.typical_offset_ms is None
    assert result.timing.largest_offset_ms is None


# Parts


def leg(*points: tuple[float, float]) -> Recording:
    arm = [[1, 0], [2, 90], [8, 90], [9, 0]]
    channels = {"right_arm": arm, "left_leg": [list(p) for p in points]}
    return recording({"seconds": 10, "channels": channels})


def matches(result: ComparisonResult) -> list[PhaseMatch]:
    wanted = phases(result, "left_leg_elevation")
    return [pair.match for pair in wanted if pair.label.value in ("raising", "lowering")]


def test_parts_without_a_partner_have_no_duration_difference() -> None:
    once, stays = leg((4, 0), (5.5, 60)), leg((4, 0))
    result = result_of(once, stays)
    assert matches(result) == [PhaseMatch.ONLY_IN_REFERENCE]
    assert matches(result_of(stays, once)) == [PhaseMatch.ONLY_IN_ATTEMPT]
    assert all(
        pair.duration_difference_ms is None
        for pair in result.phases
        if pair.match is not PhaseMatch.MATCHED
    )


def test_one_part_done_in_two_is_not_matched_with_half_of_it() -> None:
    once = leg((3, 0), (6, 80))
    twice = leg((3, 0), (4.2, 40), (4.8, 40), (6, 80))
    assert matches(result_of(once, twice)) == [PhaseMatch.SPLIT]
    assert matches(result_of(twice, once)) == [PhaseMatch.MERGED] * 2


# Refusals


def test_unfair_comparisons_are_refused() -> None:
    motion = MOTIONS["one-leg-rises"]
    front = recording(motion)
    for view, reason in (
        (View.SIDE, Refusal.DIFFERENT_VIEW),
        (View.UNKNOWN, Refusal.VIEW_NOT_COMPARABLE),
        (View.CHANGING, Refusal.VIEW_NOT_COMPARABLE),
    ):
        comparison = compare(front, recording(motion, view))
        assert (comparison.refusals, comparison.result) == ((reason,), None)
    unknown = recording(motion, View.UNKNOWN)
    assert compare(unknown, unknown).refusals == (Refusal.VIEW_NOT_COMPARABLE,)


def with_estimator(sequence: PoseSequence, **changes: str) -> PoseSequence:
    frames = tuple(
        f.model_copy(update={"estimator": f.estimator.model_copy(update=changes)})
        for f in sequence.frames
    )
    return PoseSequence(sampling_policy="every_frame", frames=frames)


def test_pose_models_must_match_but_hardware_may_differ() -> None:
    motion = recording(MOTIONS["one-leg-rises"])
    newer = Recording(with_estimator(motion.sequence, version="2"), View.SIDE)
    assert compare(motion, newer).refusals == (
        Refusal.DIFFERENT_POSE_MODEL,
        Refusal.DIFFERENT_VIEW,
    )
    gpu = Recording(with_estimator(motion.sequence, execution_provider="gpu"), View.FRONT)
    assert result_of(motion, gpu).distance == 0


def hide(motion: Motion, landmarks: Any, start: float, end: float) -> Recording:
    return recording(motion | {"hidden": [{"landmarks": landmarks, "from": start, "to": end}]})


def test_hidden_measurements_have_no_value() -> None:
    motion = MOTIONS["one-leg-rises"]
    result = result_of(recording(motion), hide(motion, ["right_knee"], 0, 6))
    hidden = difference(result, "right_knee_angle")
    assert (hidden.typical, hidden.largest, hidden.largest_reference_ms) == (None, None, None)
    assert (hidden.reference_coverage, hidden.attempt_coverage) == (1, 0)
    assert difference(result, "left_knee_angle").typical == pytest.approx(0, abs=0.1)
    assert result.cautions == (Caution.PARTLY_HIDDEN,)


def test_too_little_visible_is_refused() -> None:
    motion = MOTIONS["one-leg-rises"]
    legs = [f"{side}_{part}" for side in ("left", "right") for part in ("hip", "wrist")]
    for attempt in (hide(motion, legs, 0, 6), hide(motion, "all", 0, 6)):
        assert compare(recording(motion), attempt).refusals == (Refusal.NOT_ENOUGH_VISIBLE,)
    middle = hide(motion, "all", 2.2, 4.0)
    assert compare(recording(motion), middle).refusals == (Refusal.NOT_ENOUGH_VISIBLE,)


def test_reaching_the_limit_is_a_caution() -> None:
    arm = [[1, 0], [2, 90], [8, 90], [9, 0]]
    early, late = (
        recording({"seconds": 10, "channels": {"right_arm": arm, "left_leg": points}})
        for points in ([[2.5, 0], [3.5, 60]], [[6.5, 0], [7.5, 60]])
    )
    assert Caution.TIMING_AT_LIMIT in result_of(early, late).cautions


def test_a_mirror_view_gives_the_same_result() -> None:
    motion = recording(MOTIONS["unregistered"])
    frames = []
    for frame in motion.sequence.frames:
        landmarks = {
            space: {
                mirror_name(name): point.model_copy(update={"x": 1600 - (point.x or 0)})
                for name, point in points.items()
            }
            for space, points in frame.landmarks.items()
        }
        image = frame.image.model_copy(update={"mirrored": True})
        frames.append(frame.model_copy(update={"landmarks": landmarks, "image": image}))
    mirrored = PoseSequence(sampling_policy="every_frame", frames=tuple(frames))
    assert result_of(motion, Recording(mirrored, View.FRONT)).distance == pytest.approx(0, abs=1e-6)


def test_a_moving_camera_leaves_travel_out() -> None:
    motion = recording(MOTIONS["travel"])
    fixed = result_of(motion, motion)
    assert phases(fixed, "hip_displacement_x")
    moving = Recording(motion.sequence, View.FRONT, camera_moving=True)
    assert not phases(result_of(motion, moving), "hip_displacement_x")


def test_every_measurement_is_always_listed() -> None:
    motion = recording(MOTIONS["travel"])
    assert tuple(d.metric for d in result_of(motion, motion).differences) == MEASUREMENTS


# The command


class Replay(FakeEstimator):
    """Returns the poses of a synthetic motion, whatever the video shows."""

    def __init__(self, sequence: PoseSequence) -> None:
        super().__init__()
        self.sequence = sequence

    def estimate(self, frame: VideoFrame) -> PoseFrame:
        pose = self.sequence.frames[len(self.seen)]
        self.seen.append(frame)
        return pose.model_copy(
            update={"frame_id": frame.frame_id, "timestamp_ms": frame.timestamp_ms}
        )


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A library with one reference, and an attempt with a lower leg in another video."""
    lower = changed("one-leg-rises", left_leg=[[1, 0], [2, 50], [4, 50], [5, 0]])
    stored = Replay(pose_sequence(MOTIONS["one-leg-rises"], fps=25))
    description = ReferenceDescription(
        camera=CameraContext(view=View.FRONT),
        permission=Permission(source=Source.OWN_RECORDING, confirmed_on=date(2026, 1, 1)),
    )
    folder = tmp_path / "references"
    first = write_video(tmp_path / "reference.mp4", durations_ms=[40] * 151)
    write_video(tmp_path / "attempt.mp4", durations_ms=[40] * 151)
    # The metadata of the replayed frames is what gets compared.
    register(folder, first, description, stored, label="Leg lift")
    monkeypatch.setattr(command, "estimator_name", lambda metadata: "replay")
    monkeypatch.setattr(
        command, "create_estimator", lambda name: Replay(pose_sequence(lower, fps=25))
    )
    return folder


def test_command_describes_the_differences(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = str(folder.parent / "attempt.mp4")
    before = sorted(path.name for path in folder.parent.rglob("*"))
    assert command.main(["ref-001", video, "--view", "front"], folder=folder) == 0
    output = capsys.readouterr().out
    assert "ref-001 version 1, Leg lift" in output
    assert re.search(r"Left leg height +\d+ +-30 ", output)
    assert re.search(r"Left leg height, raising: \d\.\d s, then", output)
    assert "Differences are not mistakes" in output
    assert sorted(path.name for path in folder.parent.rglob("*")) == before, "nothing is saved"


def test_command_explains_refusals_and_errors(
    folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = str(folder.parent / "attempt.mp4")
    assert command.main(["ref-001", video, "--view", "side"], folder=folder) == 1
    assert "camera views are different" in capsys.readouterr().out
    for arguments in (["ref-009", video], ["ref-001", "missing.mp4"]):
        assert command.main([*arguments, "--view", "front"], folder=folder) == 1
        assert "error:" in capsys.readouterr().err


def test_every_reason_has_words() -> None:
    assert set(command.REFUSALS) == set(Refusal)
    assert set(command.CAUTIONS) == set(Caution)
