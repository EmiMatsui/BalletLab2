import numpy as np
import pytest

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.contracts.segments import Primitive, Reason, Segment
from motion_engine.features.kinematics import general_features
from motion_engine.preprocessing.normalize import MotionSpace
from motion_engine.segmentation.primitives import (
    Array,
    find_repetitions,
    segment_motion,
    segment_series,
    sliding_windows,
    track_for,
    windowed_slope,
)
from tests.test_kinematics import camera, estimator

FLEXION, EXTENSION = Primitive.FLEXION, Primitive.EXTENSION
HOLD, UNKNOWN = Primitive.HOLD, Primitive.UNKNOWN


def make(
    values: Array, metric: str = "left_knee_angle", *, fps: float = 30, **changes: object
) -> FeatureSeries:
    fields: dict[str, object] = {
        "metric": metric,
        "unit": Unit.DEGREES,
        "space": MotionSpace.BODY_2D,
        "frame_ids": np.arange(len(values)),
        "timestamps_ms": np.arange(len(values)) * 1000 / fps,
        "values": np.array(values, dtype=float),
        "estimator": estimator(),
    }
    return FeatureSeries(**(fields | changes))  # type: ignore[arg-type]


def path(*points: tuple[float, float], fps: float = 30) -> Array:
    """Smooth movement through (seconds, value) points, at rest at each of them."""
    times = np.arange(0, points[-1][0] + 1e-9, 1 / fps)
    result = np.full(times.shape, float(points[0][1]))
    for (t0, v0), (t1, v1) in zip(points, points[1:], strict=False):
        p = np.clip((times - t0) / (t1 - t0), 0, 1)
        result += (v1 - v0) * p**3 * (10 - 15 * p + 6 * p**2)
    return result


def segment(series: FeatureSeries) -> list[Segment]:
    track = track_for(series)
    assert track is not None
    return segment_series(series, track)


def labels(segments: list[Segment]) -> list[Primitive]:
    return [part.label for part in segments]


def moves(segments: list[Segment]) -> list[Segment]:
    return [part for part in segments if part.label not in (HOLD, UNKNOWN)]


BEND = path((0, 180), (1, 180), (2, 90), (3, 90), (4, 180), (5, 180))


# Windows and slopes


def test_sliding_windows_use_time() -> None:
    times = np.array([0, 100, 200, 300, 400, 1000, 1100, 1200], dtype=float)
    windows = [times[w].tolist() for w in sliding_windows(times, 400, 400)]
    assert windows == [[0, 100, 200, 300], [400], [1000, 1100]]
    assert list(sliding_windows(times, 5000, 100)) == []
    assert list(sliding_windows(np.zeros(0), 100, 100)) == []
    with pytest.raises(ValueError):
        list(sliding_windows(times, 100, 0))


def test_windowed_slope_is_exact_for_uneven_timing_and_long_recordings() -> None:
    times = 3_600_000 + np.cumsum(np.random.default_rng(0).uniform(10, 60, 500))
    slope = windowed_slope(times, 5 - 0.04 * times, 200)
    np.testing.assert_allclose(slope, -40, rtol=1e-6)


def test_windowed_slope_does_not_cross_gaps() -> None:
    times = np.concatenate([np.arange(5) * 40.0, 500 + np.arange(5) * 40.0])
    slope = windowed_slope(times, np.where(times < 300, 0.0, 90.0), 1000)
    np.testing.assert_allclose(slope, 0, atol=1e-9)
    assert np.isnan(windowed_slope(times[:2], np.zeros(2), 200)).all()


# Labels


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_bend_hold_stretch(fps: float) -> None:
    values = path((0, 180), (1, 180), (2, 90), (3, 90), (4, 180), (5, 180), fps=fps)
    result = segment(make(values, fps=fps))

    assert labels(result) == [HOLD, FLEXION, HOLD, EXTENSION, HOLD]
    assert result[1].start_ms == pytest.approx(1000, abs=150)
    assert result[1].end_ms == pytest.approx(2000, abs=150)
    assert result[1].change == pytest.approx(-90, abs=5)
    assert all(part.coverage == 1 for part in result)


def test_every_frame_has_exactly_one_label_for_arbitrary_motion() -> None:
    generator = np.random.default_rng(1)
    for _ in range(100):
        values = 90 + np.cumsum(generator.normal(0, generator.uniform(0.1, 8), 200))
        for start in generator.integers(0, 190, 4):
            values[start : start + generator.integers(1, 15)] = np.nan
        result = segment(make(values))
        covered = [i for part in result for i in range(part.first_index, part.last_index + 1)]
        assert covered == list(range(200))
        assert all((part.label is UNKNOWN) == (part.reason is not None) for part in result)


def test_jitter_does_not_create_movement_or_break_it() -> None:
    generator = np.random.default_rng(2)
    clean = 0
    for _ in range(100):
        # The largest spread measured for a still RTMW angle.
        still = segment(make(170 + generator.normal(0, 2.6, 150)))
        assert labels(still) == [HOLD]
        bend = segment(make(BEND + generator.normal(0, 2.6, BEND.size)))
        clean += labels(moves(bend)) == [FLEXION, EXTENSION]
    assert clean >= 95


def test_small_or_unreadable_movement_is_not_named() -> None:
    small = segment(make(path((0, 180), (1, 180), (1.2, 174), (3, 174))))
    assert not moves(small)

    slow = segment(make(path((0, 90), (12, 140))))
    drift = segment(make(np.linspace(90, 140, 300)))
    for result in (slow, drift):
        assert [(part.label, part.reason) for part in result] == [(UNKNOWN, Reason.SLOW_CHANGE)]


def test_missing_data_is_unknown_and_short_gaps_do_not_split() -> None:
    gap = BEND.copy()
    gap[70:85] = np.nan  # half a second, inside the hold
    result = segment(make(gap))
    missing = [part for part in result if part.reason is Reason.MISSING]
    assert [(part.first_index, part.last_index) for part in missing] == [(70, 84)]
    assert missing[0].change is None and missing[0].coverage == 0

    blink = BEND.copy()
    blink[44:46] = np.nan  # two frames, during the bend
    result = segment(make(blink))
    assert labels(result) == [HOLD, FLEXION, HOLD, EXTENSION, HOLD]
    assert result[1].coverage < 1

    assert labels(segment(make(np.full(50, np.nan)))) == [UNKNOWN]


def test_tracks_get_fitting_names() -> None:
    lift = path((0, -90), (0.5, -90), (1.5, 0), (2.5, 0))
    assert Primitive.RAISING in labels(segment(make(lift, "left_leg_elevation")))
    travel = path((0, 0), (0.5, 0), (1.5, 2), (2.5, 2))
    walk = make(travel, "hip_displacement_x", unit=Unit.TORSO_LENGTHS)
    assert Primitive.TRANSLATION in labels(segment(walk))
    for name in ("left_leg_direction", "knee_angle_left_minus_right"):
        assert track_for(make(lift, name, circular="direction" in name)) is None


def test_turning_is_seen_in_the_shoulders() -> None:
    seconds = np.arange(0, 4, 1 / 30)
    angle = 2 * np.pi * np.clip(seconds - 1, 0, 2)
    span = make(0.8 * np.cos(angle), "shoulder_span", unit=Unit.TORSO_LENGTHS)
    turning = [part for part in segment(span) if part.label is Primitive.TURNING]
    assert len(turning) == 4, "two turns are four swings between front and back"
    assert turning[0].start_ms == pytest.approx(1000, abs=200)
    assert turning[-1].end_ms == pytest.approx(3000, abs=200)


# Repetitions and the whole body


def bends(sizes: list[float], period: float = 1.5) -> FeatureSeries:
    points = [(0.0, 180.0), (0.5, 180.0)]
    for size in sizes:
        start = points[-1][0]
        points += [(start + period / 2, 180 - size), (start + period, 180.0)]
    return make(path(*points, (points[-1][0] + 0.5, 180.0)))


def test_repetitions_are_counted_once() -> None:
    (repeat,) = find_repetitions(segment(bends([80, 85, 78, 82])))
    assert repeat.count == 4
    assert repeat.typical_period_ms == pytest.approx(1500, abs=70)
    assert repeat.typical_change == pytest.approx(80, abs=6)


def test_different_or_too_few_movements_are_not_repetitions() -> None:
    assert find_repetitions(segment(bends([80, 80]))) == []
    assert find_repetitions(segment(bends([80, 30, 80, 30]))) == []


def test_missing_data_interrupts_repetitions() -> None:
    series = bends([80, 80, 80, 80])
    values = series.values.copy()
    values[100:115] = np.nan
    assert find_repetitions(segment(make(values))) == []


def test_body_phases_of_a_known_sequence() -> None:
    """Stand, travel, stand, disappear. No step name is involved."""
    hips = np.concatenate([np.zeros(30), np.linspace(0, 0.5, 30), np.full(30, 0.5), [np.nan] * 15])
    result = segment_motion(general_features(camera(hips.tolist())))

    body = [(part.label, part.reason) for part in result.body]
    assert (Primitive.MOVING, None) in body
    assert body[0] == (HOLD, None) and body[-1] == (UNKNOWN, Reason.MISSING)
    onset = next(part for part in result.body if part.label is Primitive.MOVING)
    assert onset.start_ms == pytest.approx(30 * 40, abs=150)
    covered = [i for part in result.body for i in range(part.first_index, part.last_index + 1)]
    assert covered == list(range(len(hips)))


def test_nothing_visible_is_unknown() -> None:
    result = segment_motion(general_features(camera([np.nan] * 20)))
    assert [(p.label, p.reason) for p in result.body] == [(UNKNOWN, Reason.MISSING)]
    assert result.repetitions == []
