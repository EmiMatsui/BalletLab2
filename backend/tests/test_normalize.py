import numpy as np
import pytest

from motion_engine.contracts.landmarks import LANDMARK_NAMES, LandmarkConvention, mirror_name
from motion_engine.contracts.pose import (
    CoordinateSpace,
    EstimatorMetadata,
    ImageInfo,
    Landmark,
    PoseFrame,
    PoseSequence,
)
from motion_engine.preprocessing.normalize import (
    MotionArrays,
    MotionSpace,
    body_scale,
    body_space,
    camera_space,
    model_space,
    torso_lengths,
)

Points = dict[str, tuple[float, float]]

# Pixels in a 1000x1000 picture. The torso is 200 long, and the left foot is lifted sideways.
STANDING: Points = {
    "left_shoulder": (540, 300),
    "right_shoulder": (460, 300),
    "left_hip": (530, 500),
    "right_hip": (470, 500),
    "left_ankle": (730, 500),
    "right_ankle": (470, 900),
    "nose": (500, 220),
}


def frame(
    points: Points,
    index: int = 0,
    *,
    size: tuple[int, int] = (1000, 1000),
    mirrored: bool = False,
    world: dict[str, tuple[float, float, float]] | None = None,
) -> PoseFrame:
    landmarks = {
        CoordinateSpace.IMAGE_PIXELS: {
            name: Landmark(x=x, y=y, valid=True) for name, (x, y) in points.items()
        }
    }
    if world:
        landmarks[CoordinateSpace.MODEL_WORLD_METERS] = {
            name: Landmark(x=x, y=y, z=z, valid=True) for name, (x, y, z) in world.items()
        }
    return PoseFrame(
        frame_id=index,
        timestamp_ms=index * 40,
        image=ImageInfo(width=size[0], height=size[1], mirrored=mirrored),
        estimator=EstimatorMetadata(
            name="fake",
            version="1",
            model="synthetic",
            convention=LandmarkConvention.MEDIAPIPE_POSE_33,
            execution_provider="cpu",
        ),
        person_detected=bool(points),
        landmarks=landmarks if points else {},
    )


def sequence(*frames: PoseFrame) -> PoseSequence:
    return PoseSequence(sampling_policy="every_frame", frames=frames)


def move(points: Points, *, scale: float = 1, dx: float = 0, dy: float = 0) -> Points:
    return {name: (x * scale + dx, y * scale + dy) for name, (x, y) in points.items()}


def assert_same(actual: MotionArrays, expected: MotionArrays) -> None:
    np.testing.assert_array_equal(actual.valid, expected.valid)
    np.testing.assert_allclose(actual.positions, expected.positions, atol=1e-9)


# Spaces and units


def test_camera_space_is_centered_with_y_up() -> None:
    motion = camera_space(sequence(frame({"nose": (750, 100)}, size=(1000, 500))))
    assert motion.space is MotionSpace.CAMERA_2D
    np.testing.assert_allclose(motion.of("nose"), [[0.5, 0.3]])


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (1000, 1000)])
def test_picture_shape_does_not_bend_angles(size: tuple[int, int]) -> None:
    corner = {"left_hip": (500.0, 500.0), "left_knee": (600.0, 500.0), "left_ankle": (500.0, 600.0)}
    motion = camera_space(sequence(frame(corner, size=size)))
    across = (motion.of("left_knee") - motion.of("left_hip"))[0]
    down = (motion.of("left_ankle") - motion.of("left_hip"))[0]
    assert np.linalg.norm(across) == pytest.approx(np.linalg.norm(down))
    assert across @ down == pytest.approx(0)


def test_body_space_has_known_values() -> None:
    motion = body_space(camera_space(sequence(frame(STANDING))))
    assert motion.space is MotionSpace.BODY_2D
    assert motion.body_scale == pytest.approx(0.2)
    np.testing.assert_allclose(motion.of("left_ankle"), [[1.15, 0]], atol=1e-9)
    np.testing.assert_allclose(motion.of("right_ankle"), [[-0.15, -2]], atol=1e-9)


def test_body_space_ignores_place_size_and_resolution() -> None:
    expected = body_space(camera_space(sequence(frame(STANDING))))
    for points, size in [
        (move(STANDING, dx=150, dy=-60), (1000, 1000)),
        (move(STANDING, scale=0.5), (1000, 1000)),
        (move(STANDING, scale=2), (3840, 2160)),
    ]:
        assert_same(body_space(camera_space(sequence(frame(points, size=size)))), expected)


def test_camera_space_keeps_travel_that_body_space_removes() -> None:
    walk = sequence(frame(STANDING), frame(move(STANDING, dx=100), 1))
    camera, body = camera_space(walk), body_space(camera_space(walk))
    np.testing.assert_allclose(np.diff(camera.of("nose"), axis=0), [[0.1, 0]], atol=1e-9)
    np.testing.assert_allclose(np.diff(body.of("nose"), axis=0), [[0, 0]], atol=1e-9)


def test_leaning_does_not_make_the_legs_grow() -> None:
    lean = STANDING | {"left_shoulder": (540, 450), "right_shoulder": (460, 450)}
    motion = body_space(camera_space(sequence(frame(STANDING), frame(lean, 1), frame(STANDING, 2))))
    ankle = motion.of("right_ankle")
    np.testing.assert_allclose(ankle, np.tile(ankle[0], (3, 1)))


def test_model_3d_uses_the_same_directions() -> None:
    world = {
        "left_shoulder": (0.1, -0.5, 0.0),
        "right_shoulder": (-0.1, -0.5, 0.0),
        "left_hip": (0.1, 0.0, 0.0),
        "right_hip": (-0.1, 0.0, 0.0),
        "nose": (0.0, -0.75, -0.25),
    }
    motion = model_space(sequence(frame(STANDING, world=world)))
    np.testing.assert_allclose(motion.of("nose"), [[0, 0.75, 0.25]])
    body = body_space(motion)
    assert body.space is MotionSpace.BODY_3D
    np.testing.assert_allclose(body.of("nose"), [[0, 1.5, 0.5]])


def test_2d_only_estimator_has_no_3d_values() -> None:
    motion = body_space(model_space(sequence(frame(STANDING))))
    assert not motion.valid.any()
    assert motion.body_scale is None


# Mirror views


@pytest.mark.parametrize("convention", list(LandmarkConvention))
def test_mirror_names_pair_up(convention: LandmarkConvention) -> None:
    names = set(LANDMARK_NAMES[convention])
    for name in names:
        assert mirror_name(name) in names
        assert mirror_name(mirror_name(name)) == name
        assert (mirror_name(name) == name) == ("left" not in name and "right" not in name) or (
            name.startswith("face_")
        )
    assert mirror_name("mouth_left") == "mouth_right"


def test_mirror_view_gives_the_same_result_as_the_normal_view() -> None:
    world = {name: (x / 500 - 1, y / 500 - 1, 0.1) for name, (x, y) in STANDING.items()}
    # What a model reports for the flipped picture: x is reversed, and so are the side names.
    seen = {mirror_name(name): (1000 - x, y) for name, (x, y) in STANDING.items()}
    seen_world = {mirror_name(name): (-x, y, z) for name, (x, y, z) in world.items()}

    normal = sequence(frame(STANDING, world=world))
    mirror = sequence(frame(seen, world=seen_world, mirrored=True))

    for space in (camera_space, model_space):
        assert_same(space(mirror), space(normal))
        assert_same(body_space(space(mirror)), body_space(space(normal)))
    assert camera_space(mirror).unmirrored
    assert not camera_space(normal).unmirrored


def test_mixed_mirroring_is_rejected() -> None:
    with pytest.raises(ValueError, match="mirrored"):
        camera_space(sequence(frame(STANDING), frame(STANDING, 1, mirrored=True)))


# Missing and degenerate data


def test_missing_points_stay_missing() -> None:
    partial = {name: point for name, point in STANDING.items() if name != "left_ankle"}
    motion = body_space(camera_space(sequence(frame(STANDING), frame(partial, 1), frame({}, 2))))

    column = motion.names.index("left_ankle")
    assert motion.valid[:, column].tolist() == [True, False, False]
    assert np.isnan(motion.positions[1, column]).all()
    assert motion.valid[1, motion.names.index("nose")]
    assert not motion.valid[2].any()
    assert motion.timestamps_ms.tolist() == [0, 40, 80]
    assert motion.frame_ids.tolist() == [0, 1, 2]


def test_frame_without_a_hip_has_no_body_position() -> None:
    no_hip = {name: point for name, point in STANDING.items() if name != "left_hip"}
    camera = camera_space(sequence(frame(STANDING), frame(no_hip, 1)))
    motion = body_space(camera)
    assert camera.valid[1].any()
    assert motion.valid[0].any() and not motion.valid[1].any()


def test_zero_length_torso_is_not_a_unit() -> None:
    collapsed = STANDING | {"left_shoulder": (530, 500), "right_shoulder": (470, 500)}

    only = camera_space(sequence(frame(collapsed)))
    assert np.isnan(torso_lengths(only)).all()
    assert body_scale(only) is None
    assert not body_space(only).valid.any()

    mixed = body_space(camera_space(sequence(frame(collapsed), frame(STANDING, 1))))
    assert mixed.body_scale == pytest.approx(0.2)
    assert np.isfinite(mixed.of("left_ankle")).all()


def test_live_frame_can_use_an_earlier_scale() -> None:
    camera = camera_space(sequence(frame(STANDING)))
    np.testing.assert_allclose(body_space(camera, scale=0.4).of("left_ankle"), [[0.575, 0]])
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="scale"):
            body_space(camera, scale=bad)


def test_misuse_is_rejected() -> None:
    body = body_space(camera_space(sequence(frame(STANDING))))
    with pytest.raises(ValueError, match="already"):
        body_space(body)
    with pytest.raises(ValueError, match="no frames"):
        camera_space(sequence())
    with pytest.raises(ValueError, match="read-only"):
        body.positions[0, 0, 0] = 1
