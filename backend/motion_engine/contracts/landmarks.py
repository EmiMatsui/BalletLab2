"""Landmark names for each model convention, in that model's output order.

Always look landmarks up by name. The same index means different joints in different
conventions. A name is shared only when both models target the same anatomical point:
MediaPipe's foot_index is not COCO's big_toe, and its single hand points are not COCO's
finger joints, so those keep distinct names.
"""

from enum import StrEnum
from typing import Final


class LandmarkConvention(StrEnum):
    MEDIAPIPE_POSE_33 = "mediapipe_pose_33"
    COCO_WHOLEBODY_133 = "coco_wholebody_133"


def _pairs(*parts: str) -> tuple[str, ...]:
    return tuple(f"{side}_{part}" for part in parts for side in ("left", "right"))


_MEDIAPIPE_POSE_33: Final = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    *_pairs("ear"),
    "mouth_left",
    "mouth_right",
    *_pairs("shoulder", "elbow", "wrist", "pinky", "index", "thumb"),
    *_pairs("hip", "knee", "ankle", "heel", "foot_index"),
)

_FINGERS: Final = ("thumb", "forefinger", "middle_finger", "ring_finger", "pinky_finger")


def _hand(side: str) -> tuple[str, ...]:
    joints = (f"{side}_{finger}_{joint}" for finger in _FINGERS for joint in range(1, 5))
    return (f"{side}_hand_root", *joints)


_COCO_WHOLEBODY_133: Final = (
    "nose",
    *_pairs("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"),
    *(f"{side}_{part}" for side in ("left", "right") for part in ("big_toe", "small_toe", "heel")),
    *(f"face_{index}" for index in range(68)),
    *_hand("left"),
    *_hand("right"),
)

LANDMARK_NAMES: Final[dict[LandmarkConvention, tuple[str, ...]]] = {
    LandmarkConvention.MEDIAPIPE_POSE_33: _MEDIAPIPE_POSE_33,
    LandmarkConvention.COCO_WHOLEBODY_133: _COCO_WHOLEBODY_133,
}

# Joints both models estimate. Only these support a like-for-like comparison.
SHARED_BODY_LANDMARKS: Final = (
    "nose",
    *_pairs("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel"),
)


def _face_mirror(index: int) -> int:
    """The face point on the other side, in the 68-point layout COCO-WholeBody uses."""
    if index in (40, 41, 46, 47):  # lower eyelids
        return 87 - index
    for first, last, total in (
        (0, 16, 16),  # jaw
        (17, 26, 43),  # eyebrows
        (31, 35, 66),  # nostrils
        (36, 45, 81),  # upper eyelids and eye corners
        (48, 54, 102),  # outer upper lip
        (55, 59, 114),  # outer lower lip
        (60, 64, 124),  # inner upper lip
        (65, 67, 132),  # inner lower lip
    ):
        if first <= index <= last:
            return total - index
    return index  # bridge of the nose


def mirror_name(name: str) -> str:
    """The same landmark on the other side of the body. Central points return themselves."""
    if name.startswith("face_"):
        return f"face_{_face_mirror(int(name.removeprefix('face_')))}"
    swap = {"left": "right", "right": "left"}
    return "_".join(swap.get(part, part) for part in name.split("_"))
