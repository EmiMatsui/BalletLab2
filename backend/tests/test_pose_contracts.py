from typing import Any

import pytest
from pydantic import ValidationError

from motion_engine.contracts.landmarks import (
    LANDMARK_NAMES,
    SHARED_BODY_LANDMARKS,
    LandmarkConvention,
)
from motion_engine.contracts.pose import (
    CoordinateSpace,
    EstimatorMetadata,
    ImageInfo,
    Landmark,
    PoseFrame,
    PoseSequence,
)

MEDIAPIPE = LandmarkConvention.MEDIAPIPE_POSE_33
COCO = LandmarkConvention.COCO_WHOLEBODY_133
PIXELS = CoordinateSpace.IMAGE_PIXELS
WORLD = CoordinateSpace.MODEL_WORLD_METERS


def make_frame(index: int = 0, version: str = "1", **overrides: Any) -> PoseFrame:
    fields: dict[str, Any] = {
        "frame_id": index,
        "timestamp_ms": index * 40.0,
        "image": ImageInfo(width=1080, height=1920),
        "estimator": EstimatorMetadata(
            name="fake",
            version=version,
            model="synthetic",
            convention=MEDIAPIPE,
            execution_provider="cpu",
        ),
        "person_detected": True,
        "landmarks": {PIXELS: {"left_knee": Landmark(x=10, y=20, valid=True)}},
    }
    return PoseFrame(**(fields | overrides))


@pytest.mark.parametrize(("convention", "count"), [(MEDIAPIPE, 33), (COCO, 133)])
def test_convention_is_complete_and_unambiguous(convention: LandmarkConvention, count: int) -> None:
    names = LANDMARK_NAMES[convention]
    assert len(names) == len(set(names)) == count


@pytest.mark.parametrize(
    ("convention", "index", "name"),
    [
        # MediaPipe Pose Landmarker documentation
        (MEDIAPIPE, 7, "left_ear"),
        (MEDIAPIPE, 11, "left_shoulder"),
        (MEDIAPIPE, 16, "right_wrist"),
        (MEDIAPIPE, 23, "left_hip"),
        (MEDIAPIPE, 28, "right_ankle"),
        (MEDIAPIPE, 29, "left_heel"),
        (MEDIAPIPE, 32, "right_foot_index"),
        # COCO-WholeBody: body 0-16, feet 17-22, face 23-90, hands 91-132
        (COCO, 5, "left_shoulder"),
        (COCO, 11, "left_hip"),
        (COCO, 16, "right_ankle"),
        (COCO, 17, "left_big_toe"),
        (COCO, 19, "left_heel"),
        (COCO, 22, "right_heel"),
        (COCO, 23, "face_0"),
        (COCO, 90, "face_67"),
        (COCO, 91, "left_hand_root"),
        (COCO, 112, "right_hand_root"),
        (COCO, 132, "right_pinky_finger_4"),
    ],
)
def test_published_index_maps_to_name(
    convention: LandmarkConvention, index: int, name: str
) -> None:
    assert LANDMARK_NAMES[convention][index] == name


def test_shared_landmarks_are_exactly_the_common_names() -> None:
    common = set(LANDMARK_NAMES[MEDIAPIPE]) & set(LANDMARK_NAMES[COCO])
    assert set(SHARED_BODY_LANDMARKS) == common


@pytest.mark.parametrize(
    "fields",
    [
        {"valid": True},
        {"valid": True, "x": 1.0},
        {"valid": False, "x": 0.0, "y": 0.0},
        {"valid": True, "x": float("nan"), "y": 0.0},
    ],
)
def test_landmark_rejects_misleading_values(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Landmark(**fields)


def test_missing_landmark_stays_missing_after_a_round_trip() -> None:
    missing = Landmark(valid=False, score=0.1)
    frame = make_frame(landmarks={PIXELS: {"left_knee": missing}})

    restored = PoseFrame.model_validate_json(frame.model_dump_json())

    assert restored == frame
    assert restored.landmarks[PIXELS]["left_knee"].x is None


def test_frame_without_a_person_is_valid_but_empty() -> None:
    assert make_frame(person_detected=False, landmarks={}).landmarks == {}
    with pytest.raises(ValidationError):
        make_frame(person_detected=False)
    with pytest.raises(ValidationError):
        make_frame(landmarks={})


def test_frame_rejects_names_from_another_convention() -> None:
    with pytest.raises(ValidationError, match="left_big_toe"):
        make_frame(landmarks={PIXELS: {"left_big_toe": Landmark(x=1, y=1, valid=True)}})


def test_frame_keeps_2d_and_estimated_3d_apart() -> None:
    flat = {"left_knee": Landmark(x=1, y=1, valid=True)}
    deep = {"left_knee": Landmark(x=0.1, y=0.2, z=0.3, valid=True)}

    assert set(make_frame(landmarks={PIXELS: flat, WORLD: deep}).landmarks) == {PIXELS, WORLD}
    with pytest.raises(ValidationError):
        make_frame(landmarks={PIXELS: deep})
    with pytest.raises(ValidationError):
        make_frame(landmarks={PIXELS: flat, WORLD: flat})


def test_sequence_requires_increasing_time_and_one_estimator() -> None:
    first, second = make_frame(0), make_frame(1)

    assert len(PoseSequence(sampling_policy="every_frame", frames=(first, second)).frames) == 2
    for frames in [
        (second, first),
        (first, first),
        (first, make_frame(1, timestamp_ms=0.0)),
        (first, make_frame(1, version="2")),
    ]:
        with pytest.raises(ValidationError):
            PoseSequence(sampling_policy="every_frame", frames=frames)
