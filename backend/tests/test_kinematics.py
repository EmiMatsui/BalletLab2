import numpy as np
import pytest

from motion_engine.contracts.features import FeatureSeries, Unit
from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention
from motion_engine.contracts.pose import EstimatorMetadata
from motion_engine.features.kinematics import (
    acceleration,
    bilateral_difference,
    direction,
    elevation,
    general_features,
    hip_displacement,
    joint_angle,
    landmark_speed,
    relative_position,
    velocity,
)
from motion_engine.preprocessing.normalize import MotionArrays, MotionSpace, body_space

UNEVEN: list[float] = [0, 33, 50, 100, 140, 150, 200, 233]


def estimator(
    convention: LandmarkConvention = LandmarkConvention.MEDIAPIPE_POSE_33,
) -> EstimatorMetadata:
    return EstimatorMetadata(
        name="fake", version="1", model="synthetic", convention=convention, execution_provider="cpu"
    )


def motion(
    points: dict[str, list[tuple[float, ...]]],
    *,
    space: MotionSpace = MotionSpace.BODY_2D,
    times: list[float] | None = None,
    convention: LandmarkConvention = LandmarkConvention.MEDIAPIPE_POSE_33,
) -> MotionArrays:
    names = LANDMARK_NAMES[convention]
    frames = len(next(iter(points.values())))
    dimensions = 3 if space in (MotionSpace.BODY_3D, MotionSpace.MODEL_3D) else 2
    positions = np.full((frames, len(names), dimensions), np.nan)
    for name, values in points.items():
        positions[:, names.index(name)] = values
    return MotionArrays(
        space=space,
        names=names,
        frame_ids=np.arange(frames),
        timestamps_ms=np.array(times or [i * 40 for i in range(frames)], dtype=float),
        positions=positions,
        valid=np.isfinite(positions).all(axis=2),
        estimator=estimator(convention),
        unmirrored=False,
    )


def series(
    values: list[float], times: list[float], *, unit: Unit = Unit.DEGREES, circular: bool = False
) -> FeatureSeries:
    return FeatureSeries(
        metric="test",
        unit=unit,
        space=MotionSpace.BODY_2D,
        frame_ids=np.arange(len(values)),
        timestamps_ms=np.array(times, dtype=float),
        values=np.array(values, dtype=float),
        estimator=estimator(),
        circular=circular,
    )


def knee(*ankles: tuple[float, float]) -> FeatureSeries:
    """The knee is at the origin and the hip is straight above it."""
    count = len(ankles)
    points: dict[str, list[tuple[float, ...]]] = {
        "left_hip": [(0.0, 1.0)] * count,
        "left_knee": [(0.0, 0.0)] * count,
        "left_ankle": list(ankles),
    }
    body = motion(points)
    return joint_angle(body, "knee", "left_hip", "left_knee", "left_ankle")


# Angles and directions


@pytest.mark.parametrize(
    ("ankle", "degrees"),
    [((0, -1), 180), ((1, 0), 90), ((-1, 0), 90), ((1, 1), 45), ((0, 1), 0), ((1e-6, -1), 180)],
)
def test_joint_angle(ankle: tuple[float, float], degrees: float) -> None:
    result = knee(ankle)
    assert result.unit is Unit.DEGREES
    assert result.values[0] == pytest.approx(degrees, abs=1e-3)


def test_joint_angle_ignores_limb_length_and_rotation() -> None:
    generator = np.random.default_rng(0)
    for _ in range(50):
        turn, bend = generator.uniform(-np.pi, np.pi), generator.uniform(0, np.pi)
        lengths = generator.uniform(0.2, 3, size=2)
        thigh = lengths[0] * np.array([np.cos(turn), np.sin(turn)])
        shin = lengths[1] * np.array([np.cos(turn + bend), np.sin(turn + bend)])
        body = motion(
            {"left_hip": [tuple(thigh)], "left_knee": [(0, 0)], "left_ankle": [tuple(shin)]}
        )
        result = joint_angle(body, "knee", "left_hip", "left_knee", "left_ankle")
        assert result.values[0] == pytest.approx(np.degrees(bend), abs=1e-6)


def test_joint_angle_in_3d() -> None:
    body = motion(
        {"left_hip": [(0, 1, 0)], "left_knee": [(0, 0, 0)], "left_ankle": [(0, 0, 1)]},
        space=MotionSpace.BODY_3D,
    )
    result = joint_angle(body, "knee", "left_hip", "left_knee", "left_ankle")
    assert result.values[0] == pytest.approx(90)
    assert result.space is MotionSpace.BODY_3D


def test_unmeasurable_angles_are_missing() -> None:
    result = knee((0, -1), (0, 0), (0.05, 0), (float("nan"), float("nan")))
    assert result.valid.tolist() == [True, False, False, False]
    assert result.coverage == 0.25


@pytest.mark.parametrize(
    ("end", "up", "heading"),
    [((1, 0), 0, 0), ((0, 1), 90, 90), ((-1, 0), 0, 180), ((0, -1), -90, -90), ((1, 1), 45, 45)],
)
def test_elevation_and_direction(end: tuple[float, float], up: float, heading: float) -> None:
    body = motion({"left_hip": [(0, 0)], "left_ankle": [end]})
    assert elevation(body, "leg", "left_hip", "left_ankle").values[0] == pytest.approx(up)
    turn = direction(body, "leg", "left_hip", "left_ankle")
    assert turn.values[0] == pytest.approx(heading)
    assert turn.circular


def test_relative_position() -> None:
    body = motion({"left_hip": [(0.1, 0.0)], "left_ankle": [(0.4, -1.5)]})
    x, y = relative_position(body, "ankle", "left_hip", "left_ankle")
    assert (x.metric, y.metric) == ("ankle_x", "ankle_y")
    assert (x.values[0], y.values[0]) == pytest.approx((0.3, -1.5))


def test_bilateral_difference() -> None:
    left, right = series([90, 170, np.nan], [0, 40, 80]), series([80, 175, 90], [0, 40, 80])
    result = bilateral_difference("difference", left, right)
    np.testing.assert_allclose(result.values, [10, -5, np.nan])

    for other in (
        series([1, 2, 3], [0, 40, 90]),
        series([1, 2, 3], [0, 40, 80], unit=Unit.TORSO_LENGTHS),
        series([1, 2, 3], [0, 40, 80], circular=True),
    ):
        with pytest.raises(ValueError):
            bilateral_difference("difference", left, other)


# Speeds


def test_velocity_and_acceleration_are_exact_with_uneven_timing() -> None:
    seconds = np.array(UNEVEN) / 1000
    source = series(list(5 + 30 * seconds + 200 * seconds**2), UNEVEN)
    speed, change = velocity(source), acceleration(source)

    np.testing.assert_allclose(speed.values[1:-1], (30 + 400 * seconds)[1:-1])
    np.testing.assert_allclose(change.values[1:-1], 400, rtol=1e-6)
    assert speed.unit is Unit.DEGREES_PER_SECOND
    assert change.unit is Unit.DEGREES_PER_SECOND_SQUARED
    for result in (speed, change):
        assert not result.valid[0] and not result.valid[-1]


def test_speed_does_not_bridge_gaps() -> None:
    # A value is missing at 80 ms, and there is a pause between 160 and 660 ms.
    times: list[float] = [0, 40, 80, 120, 160, 660, 700, 740]
    result = velocity(series([0, 1, np.nan, 3, 4, 90, 91, 92], times))
    assert result.valid.tolist() == [False, False, False, False, False, False, True, False]
    assert result.values[6] == pytest.approx(25)


def test_direction_speed_handles_wrapping() -> None:
    result = velocity(series([170, 178, -174, -166], [0, 40, 80, 120], circular=True))
    np.testing.assert_allclose(result.values[1:3], 200)
    assert not result.circular


def test_short_recordings_have_no_speed() -> None:
    assert not velocity(series([1, 2], [0, 40])).valid.any()


def test_rate_of_a_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="already a rate"):
        velocity(velocity(series([1, 2, 3], [0, 40, 80])))


def test_landmark_speed_combines_directions() -> None:
    seconds = np.array(UNEVEN) / 1000
    path: list[tuple[float, ...]] = [(3 * t, -4 * t) for t in seconds]
    result = landmark_speed(motion({"left_wrist": path}, times=UNEVEN), "left_wrist")
    np.testing.assert_allclose(result.values[1:-1], 5)
    assert result.unit is Unit.TORSO_LENGTHS_PER_SECOND


# Displacement and the standard set


def camera(
    hips: list[float], convention: LandmarkConvention = LandmarkConvention.MEDIAPIPE_POSE_33
) -> MotionArrays:
    """A standing body with a torso of 0.2 image heights, crossing the picture. NaN hides it."""
    offsets = {"hip": (0.03, 0.0), "shoulder": (0.05, 0.2), "elbow": (0.15, 0.2)}
    offsets |= {"wrist": (0.25, 0.2), "knee": (0.03, -0.2), "ankle": (0.03, -0.4)}
    points: dict[str, list[tuple[float, ...]]] = {
        f"{side}_{part}": [(x + sign * dx, dy + 0 * x) for x in hips]
        for side, sign in (("left", 1), ("right", -1))
        for part, (dx, dy) in offsets.items()
    }
    return motion(points, space=MotionSpace.CAMERA_2D, convention=convention)


def test_hip_displacement_starts_at_the_first_visible_frame() -> None:
    x, y = hip_displacement(camera([np.nan, 0.1, 0.2, 0.0]))
    np.testing.assert_allclose(x.values, [np.nan, 0, 0.5, -0.5], atol=1e-9)
    np.testing.assert_allclose(y.values, [np.nan, 0, 0, 0], atol=1e-9)
    with pytest.raises(ValueError, match="camera space"):
        hip_displacement(body_space(camera([0.0])))


@pytest.mark.parametrize(
    ("convention", "toe", "other_toe"),
    [
        (LandmarkConvention.MEDIAPIPE_POSE_33, "foot_index", "big_toe"),
        (LandmarkConvention.COCO_WHOLEBODY_133, "big_toe", "foot_index"),
    ],
)
def test_general_features_of_a_still_symmetric_pose(
    convention: LandmarkConvention, toe: str, other_toe: str
) -> None:
    features = general_features(camera([0.0, 0.1, 0.2, 0.3], convention))

    assert all(name == feature.metric for name, feature in features.items())
    np.testing.assert_allclose(features["left_knee_angle"].values, 180, atol=1e-6)
    np.testing.assert_allclose(features["left_leg_elevation"].values, -90, atol=1e-6)
    np.testing.assert_allclose(features["knee_angle_left_minus_right"].values, 0, atol=1e-6)
    np.testing.assert_allclose(features["left_ankle_speed"].values[1:3], 0, atol=1e-9)
    np.testing.assert_allclose(features["left_knee_angle_velocity"].values[1:3], 0, atol=1e-6)
    assert features["hip_displacement_x"].values[-1] == pytest.approx(1.5)
    # The toes are missing from this pose, so the metric exists but has no values.
    assert features[f"left_ankle_angle_to_{toe}"].coverage == 0
    assert f"left_ankle_angle_to_{other_toe}" not in features


def test_an_empty_recording_gives_missing_values() -> None:
    features = general_features(camera([np.nan, np.nan, np.nan]))
    assert features and all(feature.coverage == 0 for feature in features.values())


def test_camera_space_is_rejected_for_body_measurements() -> None:
    with pytest.raises(ValueError, match="body space"):
        elevation(camera([0.0]), "leg", "left_hip", "left_ankle")
