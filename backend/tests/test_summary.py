from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from motion_engine.contracts.features import Unit
from motion_engine.contracts.metrics import Issue, MetricResult, Reliability, Statistic
from motion_engine.contracts.pose import PoseSequence
from motion_engine.contracts.segments import Primitive
from motion_engine.segmentation.primitives import ANGLE_RULES, TRAVEL_RULES, TURN_RULES
from motion_engine.summary.metrics import summarize, summarize_motion
from tests.synthetic_motion import MOTIONS, pose_sequence
from tests.test_segmentation import make

NAN = float("nan")

# Shared motions with known answers


def visible_part(movement: dict[str, Any]) -> tuple[float, float, float]:
    """Start, end and change while faster than the speed that segmentation counts as moving."""
    seconds = movement["end"] - movement["start"]
    rules = {"translation": TRAVEL_RULES, "turning": TURN_RULES}.get(movement["label"], ANGLE_RULES)
    part = np.linspace(0, 1, 10_001)
    speed = abs(movement["change"]) / seconds * 30 * part**2 * (1 - part) ** 2
    moving = part[speed >= rules.stop_speed]
    start, end = moving[0], moving[-1]
    done = [part**3 * (10 - 15 * part + 6 * part**2) for part in (start, end)]
    change = movement["change"] * (done[1] - done[0])
    return movement["start"] + start * seconds, movement["start"] + end * seconds, change


def check_motion(
    name: str, sequence: PoseSequence, slack: float = 0, time_slack: float = 0
) -> None:
    expected: dict[str, Any] = MOTIONS[name]["expected"]
    summary = summarize_motion(sequence)

    for answer in expected["results"]:
        result = summary.metrics[answer["metric"]][Statistic(answer["statistic"])]
        assert result.value is not None, answer
        value = abs(result.value) if answer.get("either_sign") else result.value
        scale = slack / 100 if result.unit is Unit.TORSO_LENGTHS else slack
        assert value == pytest.approx(answer["value"], abs=answer["tolerance"] + scale), answer
        if "at" in answer:
            assert result.at_ms is not None
            nearest = min(abs(result.at_ms / 1000 - at) for at in answer["at"])
            assert nearest <= 0.05 + time_slack, answer
        assert result.issues == tuple(answer.get("issues", ()))

    for answer in expected["movements"]:
        start, end, visible_change = visible_part(answer)
        near = [
            item
            for item in summary.evidence
            if item.segment.track == answer["track"]
            and item.segment.label == answer["label"]
            and abs(item.segment.start_ms / 1000 - start) <= 0.1 + time_slack
            and abs(item.segment.end_ms / 1000 - end) <= 0.1 + time_slack
        ]
        assert len(near) == 1, answer
        change = near[0].results[0]
        assert change.statistic is Statistic.CHANGE and change.value is not None
        assert change.value == pytest.approx(visible_change, rel=0.05, abs=slack)

    counted = [(r.track, r.count) for r in summary.repetitions]
    for answer in expected["repetitions"]:
        assert (answer["track"], answer["count"]) in counted
    if not expected["repetitions"]:
        assert counted == []

    for answer in expected["unavailable"]:
        for result in summary.metrics[answer["metric"]].values():
            assert result.value is None and result.at_ms is None
            assert result.issues == (answer["issue"],)


@pytest.mark.parametrize("name", MOTIONS)
@pytest.mark.parametrize("fps", [15, 30, 60])
def test_known_motions(name: str, fps: float) -> None:
    check_motion(name, pose_sequence(MOTIONS[name], fps=fps))


@pytest.mark.parametrize("name", MOTIONS)
def test_known_motions_with_jitter(name: str) -> None:
    check_motion(name, pose_sequence(MOTIONS[name], jitter_pixels=1), slack=6, time_slack=0.15)


def test_the_result_does_not_depend_on_a_name() -> None:
    motion = MOTIONS["unregistered"]
    assert motion["family"] is None
    summary = summarize_motion(pose_sequence(motion))
    assert any(part.label is Primitive.MOVING for part in summary.body)
    assert len({item.segment.track for item in summary.evidence}) > 5


# Single numbers


def test_statistics_by_hand() -> None:
    series = make(np.array([10.0, 10, 20, 30, 40, 40, 40, 30, 30, 30]), fps=10)
    values = {s: summarize(series, s).value for s in Statistic}
    assert values[Statistic.MINIMUM] == 10
    assert values[Statistic.MAXIMUM] == 40
    assert values[Statistic.RANGE] == 30
    assert values[Statistic.MEDIAN] == 30
    assert values[Statistic.CHANGE] == 20
    assert values[Statistic.FASTEST] == pytest.approx(100)
    assert summarize(series, Statistic.FASTEST).unit is Unit.DEGREES_PER_SECOND
    assert summarize(series, Statistic.MAXIMUM).at_ms == 400


def test_an_interval_uses_only_its_own_frames() -> None:
    series = make(np.array([500.0, 1, 2, 3, 4, 500]))
    result = summarize(series, Statistic.MEDIAN, 1, 4)
    assert result.value == 2.5
    assert [result.start_ms, result.end_ms] == pytest.approx([1000 / 30, 4000 / 30])
    with pytest.raises(ValueError, match="outside"):
        summarize(series, Statistic.MEDIAN, 4, 6)


def test_one_misplaced_frame_is_not_a_peak() -> None:
    values = np.full(30, 90.0)
    values[12] = 175
    assert summarize(make(values), Statistic.MAXIMUM).value == 90


def test_peaks_need_neighbors_close_in_time() -> None:
    values = np.array([10.0, 90, 10, 10, 10, 10])
    times = np.array([0.0, 400, 800, 833, 866, 900])
    assert summarize(make(values, timestamps_ms=times), Statistic.MAXIMUM).value == 10


# Missing data


@pytest.mark.parametrize("statistic", Statistic)
def test_missing_data_never_gives_a_number(statistic: Statistic) -> None:
    for values, issue in (
        ([NAN] * 20, Issue.NOT_MEASURED),
        ([90.0] * 9 + [NAN] * 11, Issue.LOW_COVERAGE),
        ([90.0, 91], Issue.TOO_SHORT),
    ):
        result = summarize(make(np.array(values)), statistic)
        assert (result.value, result.at_ms) == (None, None)
        assert result.reliability is Reliability.UNAVAILABLE
        assert result.issues == (issue,)


def test_scattered_values_cannot_show_a_peak() -> None:
    series = make(np.array([90.0, NAN] * 10))
    assert summarize(series, Statistic.MAXIMUM).issues == (Issue.LOW_COVERAGE,)
    assert summarize(series, Statistic.MEDIAN).value == 90


def test_gaps_limit_reliability_but_do_not_change_values() -> None:
    values = np.full(100, 90.0)
    assert summarize(make(values), Statistic.MEDIAN).reliability is Reliability.USABLE
    values[40:46] = NAN  # 94% covered, but one gap of 0.2 seconds
    result = summarize(make(values), Statistic.MEDIAN)
    assert (result.value, result.coverage) == (90, 0.94)
    assert result.reliability is Reliability.LIMITED
    assert result.issues == (Issue.PARTLY_MISSING,)


def test_a_missing_end_counts_as_a_gap() -> None:
    values = np.full(100, 90.0)
    values[-6:] = NAN
    assert summarize(make(values), Statistic.MEDIAN).issues == (Issue.PARTLY_MISSING,)


def test_toe_points_of_rtmw_are_marked() -> None:
    result = summarize(make(np.full(30, 90.0), "left_ankle_angle_to_big_toe"), Statistic.MEDIAN)
    assert result.value == 90
    assert result.issues == (Issue.UNVERIFIED_POINTS,)


def test_directions_have_no_lowest_value() -> None:
    with pytest.raises(ValueError, match="cannot be summarized"):
        summarize(make(np.zeros(10), circular=True), Statistic.MINIMUM)
    summary = summarize_motion(pose_sequence(MOTIONS["travel"]))
    assert not any("direction" in name or "speed" in name for name in summary.metrics)


def test_nobody_in_the_recording() -> None:
    motion = {"seconds": 2, "channels": {}, "hidden": [{"landmarks": "all", "from": 0, "to": 2}]}
    summary = summarize_motion(pose_sequence(motion))
    results: list[MetricResult] = [r for m in summary.metrics.values() for r in m.values()]
    assert results and all(result.value is None for result in results)
    assert (summary.evidence, summary.repetitions) == ([], [])
    assert summary.quality.person_coverage == 0
    assert summary.quality.longest_without_person_ms == pytest.approx(2000)


def test_recording_quality() -> None:
    quality = summarize_motion(pose_sequence(MOTIONS["partly-hidden"])).quality
    assert quality.frames == 181
    assert quality.duration_ms == pytest.approx(6000)
    assert quality.frames_per_second == pytest.approx(30)
    assert quality.person_coverage == pytest.approx(5 / 6, abs=0.01)
    assert quality.longest_without_person_ms == pytest.approx(1000, abs=40)


def test_evidence_ids_are_unique_and_in_time_order() -> None:
    evidence = summarize_motion(pose_sequence(MOTIONS["unregistered"])).evidence
    assert [item.id for item in evidence] == [f"E{i + 1}" for i in range(len(evidence))]
    starts = [item.segment.start_ms for item in evidence]
    assert starts == sorted(starts)


def test_a_result_must_be_consistent() -> None:
    good = summarize(make(np.full(30, 90.0)), Statistic.MEDIAN)
    with pytest.raises(ValueError, match="no value"):
        replace(good, value=None)
    with pytest.raises(ValueError, match="reason"):
        replace(good, issues=(Issue.PARTLY_MISSING,))
