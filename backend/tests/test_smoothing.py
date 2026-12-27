import numpy as np
import pytest

from motion_engine.benchmark.smoothing import NOISE, RAW, choose, score
from motion_engine.features.kinematics import general_features
from motion_engine.preprocessing.normalize import body_space
from motion_engine.preprocessing.smoothing import (
    LIVE_SMOOTHING,
    Array,
    LowPass,
    OneEuro,
    Smoothing,
    low_pass,
    one_euro,
    run_causal,
    smooth,
    two_pass,
)
from tests.test_kinematics import camera

ALL = [low_pass(4), one_euro(1, 1), two_pass(4)]
CAUSAL = [low_pass(4), one_euro(1, 1)]
IDS = [smoothing.name for smoothing in ALL]
TIMES = np.arange(30) * 40.0


def noise(frames: int = 30, landmarks: int = 3) -> Array:
    return np.random.default_rng(0).normal(size=(frames, landmarks, 2))


def test_one_euro_matches_the_reference_implementation() -> None:
    # Expected values come from the authors' Python code with mincutoff=1, beta=2, dcutoff=1.
    values = np.array([0, 0.1, 0.3, 0.2, 0.9, 1.0])
    times = np.array([1000, 1040, 1060, 1110, 1150, 1200], dtype=float)
    result = run_causal(OneEuro(1, 2), values[:, np.newaxis, np.newaxis], times)
    expected = [0, 0.033498, 0.134639, 0.173158, 0.708847, 0.936916]
    np.testing.assert_allclose(result[:, 0, 0], expected, atol=1e-6)


def test_low_pass_depends_on_time_and_not_on_frame_count() -> None:
    def after_one_second(fps: int) -> float:
        times = np.arange(fps + 1) * 1000 / fps
        step = np.ones((fps + 1, 1, 1))
        step[0] = 0
        return float(run_causal(LowPass(0.3), step, times)[-1, 0, 0])

    assert after_one_second(30) == pytest.approx(after_one_second(120), abs=0.02)


@pytest.mark.parametrize("smoothing", ALL, ids=IDS)
def test_still_points_do_not_move(smoothing: Smoothing) -> None:
    still = np.full((30, 2, 2), 0.7)
    np.testing.assert_allclose(smoothing.apply(still, TIMES, 1.0), still)


@pytest.mark.parametrize("smoothing", CAUSAL, ids=[s.name for s in CAUSAL])
def test_live_filters_do_not_look_ahead(smoothing: Smoothing) -> None:
    points, changed = noise(), noise()
    changed[20:] += 5
    first = smoothing.apply(points, TIMES, 1.0)
    second = smoothing.apply(changed, TIMES, 1.0)
    np.testing.assert_array_equal(first[:20], second[:20])
    assert not np.allclose(first[20:], second[20:])


@pytest.mark.parametrize("smoothing", ALL, ids=IDS)
def test_missing_points_stay_missing_and_do_not_affect_others(smoothing: Smoothing) -> None:
    points = noise()
    gap = points.copy()
    gap[10:12, 0] = np.nan
    result = smoothing.apply(gap, TIMES, 1.0)
    np.testing.assert_array_equal(np.isnan(result), np.isnan(gap))
    np.testing.assert_array_equal(result[:, 1:], smoothing.apply(points, TIMES, 1.0)[:, 1:])


@pytest.mark.parametrize("smoothing", CAUSAL, ids=[s.name for s in CAUSAL])
def test_filter_restarts_after_a_long_gap_only(smoothing: Smoothing) -> None:
    points = noise(landmarks=1)
    points[10:15] = np.nan  # 240 ms between values
    points[20] = np.nan  # 80 ms between values
    result = smoothing.apply(points, TIMES, 1.0)
    np.testing.assert_array_equal(result[15], points[15])
    assert not np.allclose(result[21], points[21])


def test_one_euro_does_not_depend_on_direction_or_picture_size() -> None:
    points = noise().cumsum(axis=0) / 10
    turn = np.array([[0.6, -0.8], [0.8, 0.6]])
    smoothing = one_euro(1, 1)
    expected = smoothing.apply(points, TIMES, 1.0)
    np.testing.assert_allclose(smoothing.apply(points @ turn, TIMES, 1.0), expected @ turn)
    np.testing.assert_allclose(smoothing.apply(points * 0.2, TIMES, 0.2), expected * 0.2)


def test_wrong_use_is_rejected() -> None:
    for create in (lambda: LowPass(0), lambda: OneEuro(0, 1), lambda: OneEuro(1, -1)):
        with pytest.raises(ValueError):
            create()
    with pytest.raises(ValueError, match="increase"):
        run_causal(LowPass(1), noise(2), np.array([40.0, 40.0]))


def test_smoothing_is_recorded_and_done_once_before_body_space() -> None:
    raw = camera([0.0, 0.1, 0.1, 0.2])
    smoothed = smooth(raw, LIVE_SMOOTHING)
    assert raw.smoothing is None
    assert general_features(smoothed)["left_knee_angle"].smoothing == LIVE_SMOOTHING.name
    with pytest.raises(ValueError, match="already smoothed"):
        smooth(smoothed, LIVE_SMOOTHING)
    with pytest.raises(ValueError, match="body space"):
        smooth(body_space(raw), LIVE_SMOOTHING)


def test_live_setting_meets_the_limits_and_reduces_false_speed() -> None:
    for fps in (30, 15):
        raw = score(RAW, NOISE["RTMW"], fps, seed=3)
        live = score(LIVE_SMOOTHING, NOISE["RTMW"], fps, seed=3)
        assert live.acceptable
        assert live.false_speed < raw.false_speed / 2
        # The reason not to use it for exact positions.
        assert live.error["Fast kick (0.3 s up)"] > raw.error["Fast kick (0.3 s up)"]


def test_no_setting_is_chosen_when_all_exceed_the_limits() -> None:
    assert choose([low_pass(0.5)], 0.01, 30, seed=1) is None
